"""Analysis of the constant-velocity pulling runs (report §2.6).

analyse_run reads one run into a table with one row per frame of the pull.
The other functions select the production runs, find and screen ruptures and
fit the force spectrum. The notebooks add a rate column holding each run's
pulling speed (nm/ns). Values shared by every system are set here.
"""
import json
from itertools import combinations
from pathlib import Path

import mdtraj as md
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from flowproj.paths import runs_dir, structure

# --- Native contacts and Q (§2.6.1) -----------------------------------------
CUTOFF_NM = 0.8          # nm: Cα pairs closer than this in the reference are native
TOLERANCE = 1.2          # a contact is intact below 1.2 × its reference distance
MIN_SEP = {"villin": 10, "talin_R3": 7, "ribonuclease_h": 6}   # from Table A3
Q_UNFOLDED = 0.1         # a run has crossed once Q falls below this

# --- Units and protocol (Table 2) --------------------------------------------
KJMOLNM_TO_PN = 1.6605   # pN per kJ mol⁻¹ nm⁻¹ (OpenMM forces are per mole)
KT = 4.56                # pN nm: k_BT at 330 K
K_SPRING = 33.2          # pN/nm: κ = 2k, one spring (Eq. 1); loading rate = speed × κ
PRODUCTION_DX = {"villin": 12.0, "talin_R3": 18.0, "ribonuclease_h": 39.0}  # dx_max
NM_PER_RESIDUE = 0.36    # nm of extended chain per residue (A.1)

# --- Rupture detection and statistics (§2.6.2–2.6.3) -------------------------
SMOOTH = 51              # frames in the rolling median of the force
PROM_MAIN = 12           # pN: prominence of a rupture
PROM_CHECK = (10, 12, 15)   # PROM_MAIN and the thresholds it is checked against
MIN_N = 3                # fewest runs for a bootstrap interval or a fit


def resolve_min_sep(system: str, min_sep: int | None) -> int:
    """min_sep if given, otherwise the system's value in MIN_SEP."""
    if min_sep is not None:
        return min_sep
    if system not in MIN_SEP:
        raise KeyError(f"No min_sep for {system!r}: add it to MIN_SEP or pass min_sep.")
    return MIN_SEP[system]


def native_contacts(system: str,
                    min_sep: int | None = None,
                    cutoff: float = CUTOFF_NM):
    """Native contacts of the reference (minimised) structure (§2.6.1).

    Returns (pairs, ref_distances, min_sep): zero-based residue pairs, their
    Cα–Cα distances in the reference structure (nm) and the min_sep used.
    """
    min_sep = resolve_min_sep(system, min_sep)

    ref_structure = md.load(str(structure(system, "min")))

    candidate_pairs = np.array(
        [(i, j) for i, j in combinations(range(ref_structure.n_residues), 2)
          if j - i >= min_sep])

    ref_distances, contact_pairs = md.compute_contacts(
        ref_structure, contacts=candidate_pairs, scheme="ca", periodic=False)

    mask = ref_distances[0] < cutoff

    return contact_pairs[mask], ref_distances[0][mask], min_sep


def analyse_run(run_dir: Path, contact_pairs: np.ndarray, ref_distances: np.ndarray,
                min_sep: int):
    """Read one run into (pull, info): one row per frame of the pull, and a
    summary of the run.

    The contact set is passed in so that every run is scored against the same
    one; min_sep is only recorded in info.
    """
    run_dir = Path(run_dir)
    base = run_dir / run_dir.name          # the run id is also the file stem
    meta = json.loads((run_dir / "meta.json").read_text())

    if meta.get("status") != "completed":
        raise ValueError(f"{run_dir.name}: status is {meta.get('status')!r}")

    top = structure(meta["system"], "min")
    traj = md.load(f"{base}.xtc", top=str(top))
    traj.unitcell_vectors = None           # not periodic: the XTC's box means nothing

    # The force file is tab-separated; the log is CSV with a '#"..."' header.
    f = pd.read_csv(f"{base}_forces.txt", sep="\t")
    log = pd.read_csv(f"{base}_log.txt")
    log.columns = [c.strip('#" ') for c in log.columns]

    # One row per frame in all three, or stop: a mismatch would otherwise give
    # a plausible but wrong table.
    n = len(traj)
    if not (len(f) == len(log) == n):
        raise ValueError(f"{run_dir.name}: row counts differ "
                         f"traj={n} forces={len(f)} log={len(log)}")
    if traj.n_atoms != meta["n_atoms"]:
        raise ValueError(f"{run_dir.name}: topology/trajectory atom mismatch")

    # Q over every frame, so that the zero-force frames give q_baseline.
    frame_distances, _ = md.compute_contacts(traj, contacts=contact_pairs, scheme="ca",
                                   periodic=False)
    Q = (frame_distances < TOLERANCE * ref_distances).mean(axis=1)

    i0 = meta["n_frames_zero_force"]       # first frame of the pull
    if i0 < 1 or i0 >= n:
        raise ValueError(f"{run_dir.name}: n_frames_zero_force={i0} out of range")

    tp = traj[i0:]

    # .to_numpy(): combine by position. Combining by index label would fill a
    # mismatch with NaN instead of failing.
    pull = pd.DataFrame({
        "step":    log["Step"].to_numpy(),
        "time_ps": log["Time (ps)"].to_numpy(),
        "T_K":     log["Temperature (K)"].to_numpy(),
        "F_N":     f["F_N(pN)"].to_numpy(),
        "F_C":     f["F_C(pN)"].to_numpy(),
        "F_mean":  f["F_mean(pN)"].to_numpy(),
    })[i0:].reset_index(drop=True)   # row i is frame i of tp

    # Anchor travel per terminus, from the Step column so that it does not
    # depend on the report interval. The anchors move in 1000 stages (§2.4), so
    # this straight line runs at most one stage ahead (dx_max / 1000).
    s0 = log["Step"].iloc[i0 - 1]              # last zero-force step
    pull["dx"] = (pull["step"] - s0) / meta["steps_pull"] * meta["dx_max_nm"]
    pull["A"] = meta["anchor_L_mean_nm"] + 2 * pull["dx"]   # anchor separation (§2.5)

    # The N→C vector (§2.4): X_x, the extension along the pulling axis, on
    # which the springs act; X_r, the end-to-end distance; x_frac, cos θ.
    n_term, c_term = meta["pull_atoms"]
    v = tp.xyz[:, c_term, :] - tp.xyz[:, n_term, :]   # nm
    pull["X_x"] = v[:, 0]
    pull["X_r"] = np.linalg.norm(v, axis=1)
    pull["x_frac"] = pull["X_x"] / pull["X_r"]
    pull["Q"] = Q[i0:]
    pull["run_id"] = meta["run_id"]        # so that runs can be concatenated
    pull["seed"] = meta["seed"]

    k_spring = 2 * meta["k_pulling"] * KJMOLNM_TO_PN      # pN/nm: κ = 2k (Eq. 1)
    k_pair = k_spring / 2                                 # pN/nm: springs in series

    info = {
        "run_id": meta["run_id"],          # <system>_<pull_ns>ns_dx<dx_max>_seed<seed>
        "seed": meta["seed"],
        "min_sep": min_sep,
        "n_contacts": len(contact_pairs),
        "q_baseline": float(Q[:i0].mean()),        # mean Q over the zero-force frames
        "L_mean_nm": meta["anchor_L_mean_nm"],     # mean N–C distance at zero force
        "k_pair_pN_per_nm": k_pair,                # for spring_check
    }
    return pull, info


def crossing(pull: pd.DataFrame, threshold: float = Q_UNFOLDED) -> float:
    """Crossing extension (§2.6.1): the smallest X_x at which Q is below
    threshold; NaN if Q never falls below it."""
    below = pull.loc[pull["Q"] < threshold, "X_x"]
    return float(below.min()) if len(below) else float("nan")


def spring_check(pull: pd.DataFrame, k_pair: float) -> float:
    """Slope of the anchors' lead on the molecule (A − X_x) against F, times
    k_pair. The lead should be F / k_pair, so the result should be 1: a check
    of the force, the anchor schedule and the extension together."""
    lag = pull["A"] - pull["X_x"]
    slope = np.polyfit(pull["F_mean"], lag, 1)[0]   # nm per pN
    return float(slope * k_pair)


def index_runs(system: str | None = None) -> pd.DataFrame:
    """One row per meta.json under runs/, with the run's directory; only one
    system's runs if system is given."""
    cols = ["run_id", "system", "seed", "dx_max_nm", "pull_ns",
            "pull_speed_nm_per_ns", "status", "wall_clock_s"]
    paths = sorted(runs_dir().rglob("meta.json"))
    if not paths:
        return pd.DataFrame(columns=cols)
    df = pd.json_normalize([json.loads(p.read_text()) for p in paths])
    df["run_dir"] = [p.parent for p in paths]
    if system:
        df = df[df["system"] == system]
    return df[[c for c in cols if c in df.columns] + ["run_dir"]]


def production_runs(system: str) -> pd.DataFrame:
    """The production runs of one system: completed, at the production dx_max
    and outside runs/pilots."""
    runs = index_runs(system)
    keep = ((runs["status"] == "completed")
            & np.isclose(runs["dx_max_nm"], PRODUCTION_DX[system])
            & ~runs["run_dir"].map(lambda d: "pilots" in Path(d).parts))
    return runs[keep].reset_index(drop=True)


def smoothing_window(run, smooth_nm):
    """Odd number of frames spanning smooth_nm of anchor travel in this run."""
    nm_per_frame = (run["dx"].iloc[-1] - run["dx"].iloc[0]) / (len(run) - 1)
    frames = int(round(smooth_nm / nm_per_frame))
    return frames if frames % 2 == 1 else frames + 1


def equal_travel_nm(pulls, smooth_frames=SMOOTH):
    """Anchor travel spanned by smooth_frames in the run with the most travel
    per frame: the equal-travel window (§2.6.2, A.4), passed to find_ruptures
    as smooth_nm. Read from the data because the speed with the most travel
    per frame differs between systems."""
    nm_per_frame = pulls.groupby("run_id")["dx"].agg(
        lambda dx: (dx.iloc[-1] - dx.iloc[0]) / (len(dx) - 1))
    return float(smooth_frames * nm_per_frame.max())


def find_ruptures(pull, prominence_pN=PROM_MAIN, max_extension_frac=0.90,
                  smooth_frames=SMOOTH, smooth_nm=None):
    """Force peaks in every run (§2.6.2), before the lengthening screen.

    A peak is a local maximum of the force, after a centred rolling median
    over smooth_frames, with a prominence of at least prominence_pN; peaks
    beyond max_extension_frac of the run's largest extension are ignored.
    smooth_nm, if given, replaces smooth_frames by the frames spanning that
    anchor travel in each run (the equal-travel window). Peaks at low Q are
    kept, with Q_at_rupture, for the notebooks to remove.
    """
    out = []
    for run_id, run in pull.groupby("run_id"):
        run = run.reset_index(drop=True)
        window = (smoothing_window(run, smooth_nm) if smooth_nm is not None
                  else smooth_frames)
        cut = run["X_x"].max() * max_extension_frac
        run = run[run["X_x"] < cut]
        if len(run) < 10:
            continue
        force = (run["F_mean"]
                 .rolling(window, center=True, min_periods=1)
                 .median().to_numpy())
        peak_rows, props = find_peaks(force, prominence=prominence_pN)
        prominences = props["prominences"]

        # A median returns one of its input values, so one peak can appear
        # twice at exactly the same force, less than a window apart. Keep the
        # first.
        keep = np.ones(len(peak_rows), dtype=bool)
        for k in range(1, len(peak_rows)):
            if (peak_rows[k] - peak_rows[k - 1] < window
                    and force[peak_rows[k]] == force[peak_rows[k - 1]]):
                keep[k] = False
        peak_rows, prominences = peak_rows[keep], prominences[keep]

        for event, (row, prominence) in enumerate(zip(peak_rows, prominences),
                                                  start=1):
            out.append({"run_id": run_id,
                        "seed": run["seed"].iloc[0],
                        "rate": run["rate"].iloc[0],
                        "event": event,
                        "F_pN": float(force[row]),
                        "X_x_nm": float(run["X_x"].iloc[row]),
                        "Q_at_rupture": float(run["Q"].iloc[row]),
                        "time_ns": float(run["time_ps"].iloc[row]) / 1000.0,
                        "prominence_pN": float(prominence)})
    # Named columns, so that an empty result can still be filtered.
    return pd.DataFrame(out, columns=["run_id", "seed", "rate", "event", "F_pN",
                                      "X_x_nm", "Q_at_rupture", "time_ns",
                                      "prominence_pN"])


def describe_event_drops(pulls, events_all, events_kept, run_index=None):
    """Change across the force drop of each event in events_kept, from its peak
    to the lowest smoothed force before the next peak in events_all (all on
    SMOOTH-frame medians).

    Columns, after the event's run_id, rate, event, F_pN and X_x_nm:
        dQ, dX_x_nm, dX_r_nm   change in Q, extension and N–C distance
        lengthening            dX_x > 0 and dX_r at least half of dX_x (§2.6.2)
        xtc_frame              the peak's frame in the run's XTC, for VMD;
                               NaN unless run_index is given
    """
    if events_kept.empty:
        return pd.DataFrame()
    zero_force_frames = (
        {row["run_id"]: json.loads((Path(row["run_dir"]) / "meta.json")
                                   .read_text())["n_frames_zero_force"]
         for _, row in run_index.iterrows()}
        if run_index is not None else {})
    runs = dict(tuple(pulls.groupby("run_id")))
    rows = []
    for run_id, kept in events_kept.groupby("run_id"):
        run = runs[run_id].reset_index(drop=True)
        smooth = {column: (run[column]
                           .rolling(SMOOTH, center=True, min_periods=1)
                           .median().to_numpy())
                  for column in ("F_mean", "Q", "X_x", "X_r")}
        force = smooth["F_mean"]
        time_ps = run["time_ps"].to_numpy()
        peak_rows_all = sorted(
            int(np.abs(time_ps - t * 1000).argmin())
            for t in events_all.loc[events_all["run_id"] == run_id, "time_ns"])
        for _, event in kept.iterrows():
            peak_row = int(np.abs(time_ps - event["time_ns"] * 1000).argmin())
            later_peaks = [r for r in peak_rows_all if r > peak_row]
            stop_row = later_peaks[0] if later_peaks else len(run) - 1
            drop_end = peak_row + int(force[peak_row:stop_row + 1].argmin())
            rows.append({"run_id": run_id, "rate": event["rate"],
                         "event": event["event"], "F_pN": event["F_pN"],
                         "X_x_nm": event["X_x_nm"],
                         "dQ": smooth["Q"][drop_end] - smooth["Q"][peak_row],
                         "dX_x_nm": smooth["X_x"][drop_end] - smooth["X_x"][peak_row],
                         "dX_r_nm": smooth["X_r"][drop_end] - smooth["X_r"][peak_row],
                         "xtc_frame": (zero_force_frames[run_id] + peak_row
                                       if run_id in zero_force_frames else np.nan)})
    out = pd.DataFrame(rows)
    out["lengthening"] = ((out["dX_x_nm"] > 0)
                          & (out["dX_r_nm"] >= 0.5 * out["dX_x_nm"]))
    return out


def find_lengthening_ruptures(pulls, **detector):
    """find_ruptures, then the lengthening screen (§2.6.2): drop the events
    across which the molecule did not lengthen (reorientations) and renumber
    the rest 1, 2, 3... in each run. The screen uses the SMOOTH-frame median
    whatever window found the peaks."""
    events = find_ruptures(pulls, **detector)
    if events.empty:
        return events
    drops = describe_event_drops(pulls, events, events)
    keep = drops.loc[drops["lengthening"], ["run_id", "event"]]
    screened = (events.merge(keep, on=["run_id", "event"])
                .sort_values(["run_id", "event"]))
    screened["event"] = screened.groupby("run_id").cumcount() + 1
    return screened.reset_index(drop=True)


def bell_evans_fit(first_events):
    """Least-squares line through the median first-rupture force at each speed
    against log10 of the nominal loading rate, speed × K_SPRING (§2.6.3).
    Returns (slope s in pN per decade, intercept); x‡ = 2.303 KT / s (Eq. 3)."""
    median_F = first_events.groupby("rate")["F_pN"].median()
    log_rate = np.log10(median_F.index.to_numpy() * K_SPRING * 1e9)   # pN/s
    slope, intercept = np.polyfit(log_rate, median_F.to_numpy(), 1)
    return slope, intercept


def slope_interval(first_events, n_boot=5000, seed=0):
    """68% bootstrap interval on the slope (§2.6.3): the 16th and 84th
    percentiles of n_boot refits, with runs resampled within each speed."""
    rng_fit = np.random.default_rng(seed)
    forces_by_rate = {rate: tier["F_pN"].to_numpy()
                      for rate, tier in first_events.groupby("rate")}
    log_rate = np.log10(np.array(list(forces_by_rate)) * K_SPRING * 1e9)  # pN/s
    boot_slopes = []
    for _ in range(n_boot):
        resampled_medians = [np.median(rng_fit.choice(forces, len(forces)))
                             for forces in forces_by_rate.values()]
        boot_slopes.append(np.polyfit(log_rate, resampled_medians, 1)[0])
    return tuple(np.percentile(boot_slopes, [16, 84]))


def paired_slope_interval(first_events, n_boot=5000, seed=0):
    """As slope_interval, but resampling seeds, each with its runs at every
    speed (§2.6.3, A.6). Seeds are resampled within groups that have runs at
    the same speeds, so that each speed keeps its number of runs."""
    force_by_seed = first_events.pivot_table(index="seed", columns="rate",
                                             values="F_pN")
    rng_paired = np.random.default_rng(seed)
    rates = sorted(force_by_seed.columns)
    log_rate = np.log10(np.array(rates) * K_SPRING * 1e9)        # pN/s
    groups = [g.index.to_numpy() for _, g in force_by_seed.notna().groupby(rates)]
    slopes = []
    for _ in range(n_boot):
        drawn = np.concatenate([rng_paired.choice(g, len(g)) for g in groups])
        medians = np.nanmedian(force_by_seed.loc[drawn, rates].to_numpy(), axis=0)
        slopes.append(np.polyfit(log_rate, medians, 1)[0])
    return tuple(np.percentile(slopes, [16, 84]))