#!/usr/bin/env python
"""Constant-velocity pulling of one protein in implicit solvent (report §2.3–2.5).

After a zero-force stage, two springs on the terminal atoms, acting on x only,
pull the protein apart at constant speed. Writes <outroot>/<run_id>/ (runs/
by default): trajectory, log, forces and meta.json. The commands used are in
jobs/ and the README.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import mdtraj as md
import openmm as omm
import openmm.app as app
import openmm.unit as u

PROTOCOL_VERSION = 2

# Parameters (Table 2).
# ---------------------------------------------------------------------------
TEMPERATURE    = 330 * u.kelvin
TIMESTEP       = 2.0 * u.femtoseconds
FRICTION       = 1.0 / u.picosecond
K_PULLING      = 10 * u.kilojoules_per_mole / u.nanometer**2
FORCEFIELD     = ["amber99sbildn.xml", "amber99_obc.xml"]
NONBONDED      = "CutoffNonPeriodic"
CONSTRAINTS    = "HBonds"
N_SPLIT        = 1000    # anchor stages over the pull (§2.4)
RESIDUE_RISE   = 0.36    # nm per residue in a fully extended backbone (A.1)
ANCHOR_NS      = 0.5     # window over which L_mean is measured (§2.4)
ANCHOR_SAMPLES = 500     # one sample every 1 ps

# Force on a single molecule from a gradient of 1 kJ/mol/nm, in pN.
KJMOLNM_TO_PN = (
    1 * u.kilojoules_per_mole / u.nanometer / u.AVOGADRO_CONSTANT_NA
).value_in_unit(u.piconewton)


class ForceReporter:
    """Write pulling forces to a tab-separated file, one row per report.

    Columns:
        Epull(kJ/mol)  potential energy of the pulling springs alone
        F_N(pN)        force magnitude on the N-terminal atom
        F_C(pN)        force magnitude on the C-terminal atom
        F_mean(pN)     mean of the two: the recorded force F (§2.5)

    Forces are read from one force group so that bonds, angles, electrostatics
    and solvent do not contribute, and divided by Avogadro's number because
    OpenMM works per mole while this system is a single molecule.
    """

    def __init__(self, path, report_interval, atom_n, atom_c, force_group):
        self._out = open(path, "w")
        self._interval = report_interval
        self._atom_n = int(atom_n)
        self._atom_c = int(atom_c)
        self._group = int(force_group)
        self._out.write("Epull(kJ/mol)\tF_N(pN)\tF_C(pN)\tF_mean(pN)\n")

    # report() asks for the springs' force group itself
    def describeNextReport(self, simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return (steps, False, False, True, False, None)

    def report(self, simulation, state):
        state = simulation.context.getState(
            getEnergy=True, getForces=True, groups={self._group}
        )
        forces = state.getForces(asNumpy=True) / u.AVOGADRO_CONSTANT_NA
        f_n = np.linalg.norm(forces[self._atom_n].value_in_unit(u.piconewton))
        f_c = np.linalg.norm(forces[self._atom_c].value_in_unit(u.piconewton))
        epull = state.getPotentialEnergy().value_in_unit(u.kilojoules_per_mole)
        self._out.write(f"{epull}\t{f_n}\t{f_c}\t{(f_n + f_c) / 2}\n")
        self._out.flush()

    def close(self):
        if not self._out.closed:
            self._out.close()


# Helpers
# ---------------------------------------------------------------------------

def to_py(x):
    """numpy scalar -> plain python, so json.dumps works."""
    return x.item() if isinstance(x, np.generic) else x


def atom_label(top, i):
    a = top.atom(int(i))
    return f"{a.residue.name}{a.residue.resSeq}-{a.name}"


def x_fraction(v):
    """cos θ between v and +x (§2.4): 1 when v lies along +x."""
    return float(v[0] / np.linalg.norm(v))


def rotation_onto_x(v):
    """Rotation that takes v onto +x.
    """
    v = np.asarray(v, dtype=float)
    R, _ = Rotation.align_vectors(np.array([[1.0, 0.0, 0.0]]),
                                  v[None, :] / np.linalg.norm(v))
    return R


def build_simulation(topology, system, seed, requested):
    """Create a Simulation on the requested platform.

    'auto' falls back CUDA -> OpenCL -> CPU. Anything else must be available
    or the run refuses to start: on the CPU a run is far slower and its
    trajectories will not reproduce the CUDA ones.
    """
    order = ["CUDA", "OpenCL", "CPU"] if requested == "auto" else [requested]
    last = None
    for name in order:
        try:
            plat = omm.Platform.getPlatformByName(name)
            props = {"Precision": "mixed"} if name in ("CUDA", "OpenCL") else {}
            # A fresh integrator per attempt
            integrator = omm.LangevinMiddleIntegrator(TEMPERATURE, FRICTION, TIMESTEP)
            integrator.setRandomNumberSeed(seed)
            sim = app.Simulation(topology, system, integrator, plat, props)
            if requested == "auto" and name != "CUDA":
                print(f"*** WARNING: fell back to {name}. Far slower than CUDA, "
                      f"and will not reproduce CUDA trajectories. ***")
            return sim
        except Exception as exc:
            last = exc
            if requested == "auto":
                print(f"  platform {name} unavailable: {exc}")

    available = [omm.Platform.getPlatform(i).getName()
                 for i in range(omm.Platform.getNumPlatforms())]
    raise RuntimeError(
        f"Platform '{requested}' is not usable: {last}\n"
        f"OpenMM sees: {available}\n"
        f"If this should be a GPU node, check nvidia-smi and "
        f"$CUDA_VISIBLE_DEVICES. To run anyway: --platform auto, or "
        f"--platform CPU --allow-cpu."
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("system", help="basename of <system>_start.pdb, e.g. villin")
    p.add_argument("--seed", type=int, required=True,
                   help="RNG seed; 0 lets OpenMM choose and is NOT reproducible")
    p.add_argument("--pull-ns", type=float, default=100.0,
                   help="duration of the pulling phase")
    p.add_argument("--equil-ns", type=float, default=2.0,
                   help="zero-force equilibration before pulling")
    p.add_argument("--dx-max", type=float, default=15.0,
                   help="anchor travel per terminus in nm; total extension is twice this")
    p.add_argument("--frames", type=int, default=4000,
                   help="frames written during the pulling phase")
    p.add_argument("--root", default=None,
                   help="project root; defaults to $FLOW_PROJECT_ROOT or this script's directory")
    p.add_argument("--outroot", default="runs")
    p.add_argument("--platform", default=None,
                   choices=["auto", "CUDA", "OpenCL", "CPU"],
                   help="default: CUDA, or CPU for --dry-run")
    p.add_argument("--allow-cpu", action="store_true",
                   help="permit a production run on the CPU platform")
    p.add_argument("--write-h5", action="store_true",
                   help="also write an HDF5 trajectory (duplicates the XTC)")
    p.add_argument("--dry-run", action="store_true",
                   help="set up, print geometry and metadata, exit without simulating")
    return p.parse_args(argv)


# Setup
# ---------------------------------------------------------------------------

args = parse_args()

root = Path(args.root or os.environ.get("FLOW_PROJECT_ROOT")
            or Path(__file__).resolve().parent).expanduser().resolve()
os.chdir(root)
print(f"project root: {root}")

if args.seed == 0:
    print("WARNING: seed 0 - OpenMM picks randomly. This run is NOT reproducible.")

steps      = int(round((args.pull_ns * u.nanoseconds) / TIMESTEP))
eq_steps   = int(round((args.equil_ns * u.nanoseconds) / TIMESTEP))
# One frame every report_int steps for the whole run, zero-force stage
# included; --frames sets it from the pull.
report_int = max(1, steps // args.frames)

# --- structure ------------------------------------------------------------
pdb_path = root / "structures_start" / f"{args.system}_start.pdb"
if not pdb_path.exists():
    sys.exit(f"No such structure: {pdb_path}\n"
                          f"Available: {sorted(p.name for p in (root / 'structures_start').glob('*_start.pdb'))}")

pdb = md.load(str(pdb_path))
topology = pdb.topology.to_openmm()

prot = pdb.topology.select("protein")
first_res = pdb.topology.atom(prot[0]).residue.index
last_res = pdb.topology.atom(prot[-1]).residue.index
n_term = int(pdb.topology.select(f"resid {first_res} and name N")[0])
c_term = int(pdb.topology.select(f"resid {last_res} and name C")[0])

res = list(pdb.topology.residues)
print(f"{args.system}: {pdb.n_atoms} atoms, {pdb.n_residues} residues, "
      f"{res[0].name}{res[0].resSeq} -> {res[-1].name}{res[-1].resSeq}")
print(f"pulling {atom_label(pdb.topology, n_term)} (atom {n_term}) and "
      f"{atom_label(pdb.topology, c_term)} (atom {c_term})")

# --- rotate the N->C vector onto +x, the pulling axis (§2.4) --------------
xyz = pdb.xyz[0]
v0 = xyz[c_term] - xyz[n_term]
print(f"x-alignment before rotation: {x_fraction(v0):.3f}")
pdb.xyz[0] = rotation_onto_x(v0).apply(xyz - xyz.mean(axis=0)).astype(np.float32)
v1 = pdb.xyz[0][c_term] - pdb.xyz[0][n_term]
print(f"x-alignment after rotation:  {x_fraction(v1):.3f}")

# dx_max of the production runs (Table 2).
DX_MAX_PROTOCOL = {
    "villin": 12.0,
    "talin_R3": 18.0,
    "ribonuclease_h": 39.0
}

L_native  = float(np.linalg.norm(v1))
L_contour = (pdb.n_residues - 1) * RESIDUE_RISE
print(f"native N-C {L_native:.1f} nm, contour ~{L_contour:.1f} nm")

expected = DX_MAX_PROTOCOL.get(args.system)
if expected is None:
    print(f"NOTE: no frozen dx_max for '{args.system}'. Using {args.dx_max:g} nm. "
          f"Add it to DX_MAX_PROTOCOL once decided.")
elif abs(args.dx_max - expected) > 1e-6 and args.dx_max != 0:
    print(f"*** WARNING: dx_max={args.dx_max:g} but the frozen value for "
          f"'{args.system}' is {expected:g}. Deliberate? ***")

# --- system ---------------------------------------------------------------
forcefield = app.ForceField(*FORCEFIELD)
system = forcefield.createSystem(
    topology,
    nonbondedMethod=getattr(app, NONBONDED),
    constraints=getattr(app, CONSTRAINTS),
)

# Harmonic spring on x only: E = kx*(x - xz)^2 (Eq. 1). No 1/2 prefactor, so
# each spring's stiffness is κ = 2*kx. y and z are unrestrained.
external = omm.CustomExternalForce("kx*(x-xz)^2")
system.addForce(external)
external.addPerParticleParameter("kx")
external.addPerParticleParameter("xz")

k_val = K_PULLING.value_in_unit(u.kilojoules_per_mole / u.nanometer**2)

# kx starts at 0 so equilibration is at zero force. Stiffness is
# switched on after equilibration, once the anchors have been set.
external.addParticle(n_term, [0.0, float(pdb.xyz[0][n_term][0])])
external.addParticle(c_term, [0.0, float(pdb.xyz[0][c_term][0])])

# One force group per force, so the reporter can query the springs alone.
pull_group = None
for i, f in enumerate(system.getForces()):
    f.setForceGroup(i)
    if isinstance(f, omm.CustomExternalForce):
        pull_group = i
print(f"pulling force is group {pull_group}")

platform_req = args.platform or ("CPU" if args.dry_run else "CUDA")
simulation = build_simulation(topology, system, args.seed, platform_req)
platform_used = simulation.context.getPlatform().getName()
print(f"platform: {platform_used}")
if platform_used == "CPU" and not args.dry_run and not args.allow_cpu:
    sys.exit("Refusing to start a production run on the CPU platform. "
             "Pass --allow-cpu if this is intended.")

simulation.context.setPositions(pdb.xyz[0])

# The first run of each system writes the minimised structure, the reference
# for the native contacts (§2.4). Its residues are numbered from 1 (README).
ref_pdb = root / "structures_minimised" / f"{args.system}_min.pdb"
if args.dry_run:
    print("--dry-run: skipping minimisation, not writing the RMSD reference")
else:
    simulation.minimizeEnergy()
    if not ref_pdb.exists():
        with open(ref_pdb, "w") as fh:
            app.PDBFile.writeFile(
                topology,
                simulation.context.getState(getPositions=True).getPositions(),
                fh,
            )
        print(f"wrote {ref_pdb.name}")
    simulation.context.setVelocitiesToTemperature(TEMPERATURE, args.seed)

# --- derived quantities ---------------------------------------------------
# f_max: the force on a rigid molecule at full travel, so f_max / pull_ns is
# the nominal loading rate κv (§2.4).
f_max = 2 * k_val * args.dx_max * KJMOLNM_TO_PN
report_ps = (report_int * TIMESTEP).value_in_unit(u.picosecond)
anchor_steps = int(round((ANCHOR_NS * u.nanoseconds) / TIMESTEP))
n_frames_eq = eq_steps // report_int
n_frames_pull = steps // report_int

run_id = f"{args.system}_{args.pull_ns:g}ns_dx{args.dx_max:g}_seed{args.seed:02d}"

print(f"\nrun_id: {run_id}")
print(f"report every {report_int} steps = {report_ps:g} ps "
      f"({n_frames_eq} equil + {n_frames_pull} pull frames)")
print(f"pull speed {args.dx_max / args.pull_ns:.3f} nm/ns per anchor")
print(f"F_max {f_max:.0f} pN, loading rate {f_max / args.pull_ns:.1f} pN/ns")

# --- metadata -------------------------------------------------------------
outdir = root / args.outroot / run_id
base = outdir / run_id
meta_path = outdir / "meta.json"

meta = {
    # provenance
    "run_id": run_id,
    "protocol_version": PROTOCOL_VERSION,
    "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "script": Path(__file__).name,
    "command": " ".join(sys.argv),
    "hostname": socket.gethostname(),
    "status": "running",

    # molecular system
    "system": args.system,
    "topology": pdb_path.name,
    "rmsd_reference": ref_pdb.name,   # the native-contact reference
    "n_atoms": int(pdb.n_atoms),
    "n_residues": int(pdb.n_residues),
    "first_residue": f"{res[0].name}{res[0].resSeq}",
    "last_residue": f"{res[-1].name}{res[-1].resSeq}",
    "native_NC_nm": L_native,
    "contour_nm": L_contour,

    # what was pulled
    "pull_atoms": [n_term, c_term],
    "pull_atom_labels": [atom_label(pdb.topology, n_term),
                         atom_label(pdb.topology, c_term)],
    "potential": "kx*(x-xz)^2",
    "k_pulling": k_val,
    "k_effective": 2 * k_val,
    "dx_max_protocol": expected,
    "dx_max_nm": float(args.dx_max),
    "n_split": N_SPLIT,
    "zero_force_equilibration": True,
    "realigned_after_equilibration": True,

    # physics
    "forcefield": FORCEFIELD,
    "implicit_solvent": "OBC",
    "nonbonded": NONBONDED,
    "periodic": False,
    "constraints": CONSTRAINTS,
    "integrator": "LangevinMiddle",
    "temperature_K": TEMPERATURE.value_in_unit(u.kelvin),
    "friction_per_ps": FRICTION.value_in_unit(u.picosecond**-1),
    "timestep_fs": TIMESTEP.value_in_unit(u.femtoseconds),
    "seed": args.seed,
    "reproducible": args.seed != 0,
    "platform": platform_used,

    # timing
    "steps_equil": eq_steps,
    "steps_pull": steps,
    "report_interval": report_int,
    "report_ps": report_ps,
    "equil_ns": float(args.equil_ns),
    "anchor_ns": ANCHOR_NS,
    "anchor_samples": ANCHOR_SAMPLES,
    "n_frames_zero_force": int((eq_steps + anchor_steps) // report_int),
    "pull_ns": float(args.pull_ns),
    "total_ns": float(args.equil_ns + ANCHOR_NS + args.pull_ns),
    "n_frames_equil": int(n_frames_eq),
    "n_frames_pull": int(n_frames_pull),

    # derived
    "pull_speed_nm_per_ns": float(args.dx_max / args.pull_ns),
    "f_max_pN": float(f_max),
    "loading_rate_pN_per_ns": float(f_max / args.pull_ns),
    "x_alignment_initial": x_fraction(v1),
}

if args.dry_run:
    print("\n--dry-run: full setup validated, exiting without simulating.")
    print(json.dumps(meta, indent=2, default=to_py))
    sys.exit(0)

outdir.mkdir(parents=True, exist_ok=True)


def write_meta(**updates):
    meta.update(updates)
    meta_path.write_text(json.dumps(meta, indent=2, default=to_py))


write_meta()                              
print(f"wrote {meta_path}")

# --- reporters ------------------------------------------------------------
reporters = []
xtc_reporter = md.reporters.XTCReporter(f"{base}.xtc", report_int)
simulation.reporters.append(xtc_reporter)
reporters.append(xtc_reporter)

if args.write_h5:
    h5_reporter = md.reporters.HDF5Reporter(f"{base}.h5", report_int, velocities=False)
    simulation.reporters.append(h5_reporter)
    reporters.append(h5_reporter)

simulation.reporters.append(app.StateDataReporter(
    f"{base}_log.txt", report_int,
    step=True, time=True, potentialEnergy=True,
    totalEnergy=True, temperature=True, speed=True))

force_reporter = ForceReporter(f"{base}_forces.txt", report_int,
                               n_term, c_term, pull_group)
simulation.reporters.append(force_reporter)
reporters.append(force_reporter)


# Run
# ---------------------------------------------------------------------------
t0 = time.time()
try:
    # --- equilibration at zero force -------------------------------------
    print(f"\nequilibrating {args.equil_ns:g} ns at zero force...")
    simulation.step(eq_steps)

    # --- L_mean: the mean N-C distance, still at zero force (§2.4) --------
    # The N-C distance, unlike x, does not change as the molecule rotates.
    # Anchoring at its mean puts zero spring force at the mean length.
    chunk = max(1, anchor_steps // ANCHOR_SAMPLES)
    L = np.empty(ANCHOR_SAMPLES)
    for i in range(ANCHOR_SAMPLES):
        simulation.step(chunk)
        p = (simulation.context.getState(getPositions=True)
             .getPositions(asNumpy=True).value_in_unit(u.nanometer))
        L[i] = np.linalg.norm(p[c_term] - p[n_term])
    L_mean, L_sd = float(L.mean()), float(L.std())
    print(f"N-C separation over {ANCHOR_NS:g} ns: {L_mean:.3f} +/- {L_sd:.3f} nm")

    # --- realign onto the pulling axis ------------------------------
    state = simulation.context.getState(getPositions=True, getVelocities=True)
    pos = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    vel = state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)

    v_eq = pos[c_term] - pos[n_term]
    frac_eq = x_fraction(v_eq)
    print(f"x-alignment after equilibration: {frac_eq:.3f}")

    R_eq = rotation_onto_x(v_eq)
    pos = R_eq.apply(pos - pos.mean(axis=0))
    vel = R_eq.apply(vel)
    simulation.context.setPositions(pos * u.nanometer)
    simulation.context.setVelocities(vel * (u.nanometer / u.picosecond))

    frac_re = x_fraction(pos[c_term] - pos[n_term])
    print(f"x-alignment after realignment:   {frac_re:.3f}")

    # --- anchors: midpoint +/- half the mean separation -------------------
    # pre: each spring's stretch at switch-on, the pre-stretch (A.2).
    x_mid = 0.5 * (float(pos[n_term][0]) + float(pos[c_term][0]))
    x0_n, x0_c = x_mid - L_mean / 2, x_mid + L_mean / 2
    pre = abs(float(pos[c_term][0] - pos[n_term][0]) - L_mean) / 2
    print(f"anchors: N {x0_n:+.3f}, C {x0_c:+.3f} nm | "
          f"initial pre-stretch {pre:.3f} nm = {pre * 2 * k_val * KJMOLNM_TO_PN:.1f} pN")

    external.setParticleParameters(0, n_term, [k_val, x0_n])
    external.setParticleParameters(1, c_term, [k_val, x0_c])
    external.updateParametersInContext(simulation.context)

    write_meta(anchor_x0_nm=[x0_n, x0_c],
               anchor_L_mean_nm=L_mean,
               anchor_L_sd_nm=L_sd,
               initial_pre_stretch_nm=pre,
               x_alignment_after_equil=frac_eq,
               x_alignment_after_realign=frac_re)

    # --- pull ------------------------------------------------------------
    # Each anchor moves dx_max / N_SPLIT after each block of steps (§2.4);
    # steps must be a multiple of N_SPLIT, as in every run here. Slot 0 is
    # the N-terminal spring, slot 1 the C-terminal.
    print(f"pulling {args.pull_ns:g} ns...")
    for i in range(N_SPLIT):
        simulation.step(steps // N_SPLIT)
        dx = ((i + 1) / N_SPLIT) * args.dx_max
        external.setParticleParameters(0, n_term, [k_val, x0_n - dx])
        external.setParticleParameters(1, c_term, [k_val, x0_c + dx])
        external.updateParametersInContext(simulation.context)

    write_meta(status="completed")
    print("completed")

except BaseException as exc:
    write_meta(status="failed", error=f"{type(exc).__name__}: {exc}")
    raise

finally:
    for r in reporters:
        r.close()
    write_meta(wall_clock_s=round(time.time() - t0, 1))
