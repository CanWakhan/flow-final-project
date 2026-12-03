# How slow is slow enough? Code for the MSc report

Code behind the report *How slow is slow enough? The case for flow-enhanced sampling of non-equilibrium protein unfolding* (MSc Bioinformatics, Birkbeck, 2026): constant-velocity pulling of villin HP67, talin R3 and RNase H in implicit solvent with OpenMM. Section numbers (§) refer to the report.

## Contents

| Path | What it is |
|---|---|
| `pdb_fixer.py` | Starting structures from the PDB files (§2.2) |
| `pulling_linear_position.py` | The simulations: pulls, pilots and zero-force controls (§2.3–2.5) |
| `jobs/pull_prod.sh`, `jobs/zero_force.sh` | The Slurm job scripts that ran the pulls and the zero-force controls |
| `flowproj/analysis.py` | Analysis functions and the constants shared by every system (§2.6) |
| `flowproj/paths.py` | Where the project's files are |
| `notebooks/pulling_analysis.ipynb` | Analysis of one system, run once per system |
| `notebooks/pulling_analysis_<system>.ipynb` | The three executed copies: the record of the results |
| `notebooks/cross_system.ipynb` | Set-up checks, Figure 2 and Table 3 |
| `notebooks/pilots.ipynb` | Anchor travel from the pilots (Table A1) |
| `notebooks/html/` | The five executed notebooks as HTML |
| `structures_start/` | Starting structures, from `pdb_fixer.py` |
| `structures_minimised/` | Minimised structures, the reference for the native contacts (§2.6.1) |
| `figures/` | Figures written by the notebooks |
| `results/` | CSV files written by the notebooks: per-system results and Table 3 |
| `environment.yml` | Conda environment |
| `pyproject.toml` | Makes `flowproj` installable |
| `.flowproj` | Empty file marking the project root |

The trajectories (`runs/`, `zero_force/`) are not included.

## Set-up

    conda env create -f environment.yml
    conda activate fold_star_env
    pip install -e .

`flowproj` takes the project root from `$FLOW_PROJECT_ROOT` or, if that is unset, from the nearest `.flowproj` file at or above the working directory. The simulation script takes it from `--root`, then `$FLOW_PROJECT_ROOT`, then its own folder.

The simulations need an NVIDIA GPU: these were run on OpenMM 8.0.0 on the CUDA platform, mixed precision, GeForce RTX 5080 card. The analysis runs on any machine that holds the trajectories.

## Running order

1. **Structures (§2.2).** From the PDB entries 2RJY, 2L7A and 2RN2:

       python pdb_fixer.py 2RJY villin
       python pdb_fixer.py 2L7A talin_R3
       python pdb_fixer.py 2RN2 ribonuclease_h

   then move the `<system>_start.pdb` files into `structures_start/`.

2. **Pilots (§2.4, A.3).** Five or six runs per system at 1.5 nm/ns with a longer anchor travel (villin 10 ns and 15 nm, talin R3 18 ns and 27 nm, RNase H 28 ns and 42 nm), in `runs/pilots/`. `notebooks/pilots.ipynb` then gives Table A1 and dx_max.

3. **Production pulls (§2.3–2.4).** `jobs/pull_prod.sh <system> <dx_max> <speed> <frames>`, one array task per seed: dx_max 12, 18 and 39 nm (villin, talin R3, RNase H); speeds 1.5, 0.15 and 0.015 nm/ns; seeds 101–130, or 101–115 at 0.015 nm/ns; frames as in Table A2. For example:

       sbatch --job-name=talin_prod --array=101-130 jobs/pull_prod.sh talin_R3 18 1.5 4000

   The first run of each system writes `structures_minimised/<system>_min.pdb`; later runs leave it unchanged. Each run's exact command is in its `meta.json`.

4. **Zero-force controls (§2.4).** `jobs/zero_force.sh <system> <ns>`, seeds 101–103: 800, 1200 and 2600 ns for villin, talin R3 and RNase H.

5. **Analysis of each system.** From `notebooks/`:

       FLOW_SYSTEM=talin_R3 jupyter nbconvert --to notebook --execute pulling_analysis.ipynb --output pulling_analysis_talin_R3.ipynb --ExecutePreprocessor.timeout=-1

   with `FLOW_SYSTEM` set to `villin`, `talin_R3` or `ribonuclease_h`. Setting `RUN_SLOW_CHECKS = True` in the first cell reruns the min_sep sweep of Table A3, which reloads every run ten times.

6. **Cross-system results.** `notebooks/cross_system.ipynb`, once all three systems are done. Then, from `notebooks/`, the HTML copies:

       jupyter nbconvert --to html --output-dir html pulling_analysis_villin.ipynb pulling_analysis_talin_R3.ipynb pulling_analysis_ribonuclease_h.ipynb cross_system.ipynb pilots.ipynb

## Where each result comes from

| Report | Notebook | Output |
|---|---|---|
| Figure 1 (one panel per system) | `pulling_analysis` | `figures/fig1_force_extension_<system>.png` |
| Figure 2 | `cross_system` | `figures/fig2_force_spectra.png` |
| Figure 3 (one panel per system) | `pulling_analysis` | `figures/fig3_first_step_<system>.png` |
| Figure 4 (one panel per system) | `pulling_analysis` | `figures/fig4_q_at_distance_<system>.png` |
| Figure 5 | `pulling_analysis` (RNase H) | `figures/fig5_strands_ribonuclease_h.png` |
| Figure A1 (one panel per system) | `pulling_analysis` | `figures/figA1_zero_force_<system>.png` |
| Table 3 | `cross_system` | `results/table3_robustness.csv` |
| Tables A2–A4 and the values in §3 | `pulling_analysis` | printed |
| Table A1 | `pilots` | printed |
| Set-up checks (§2.4, A.2) | `cross_system` | printed |

`pulling_analysis` passes its results to `cross_system` through `results/first_ruptures_<system>.csv` and `results/systematics_<system>.csv`.

## Notes

- Bootstrap intervals and permutation tests use fixed random seeds, so the same trajectories give the same intervals.
- The CUDA platform is not bit-identical by default, so new runs with the same seeds reproduce the statistics, not the exact trajectories.
- Residue numbers: `structures_start/` keeps the deposited numbering. `structures_minimised/`, and so every trajectory read with it, numbers residues from 1: the deposited number minus 12 in villin and minus 780 in talin R3, unchanged in RNase H.
- In the job scripts, paths starting `/path/to/` stand for those of the cluster used (I have addedd this placeholder to avoid disclosing my personal path on Birkbeck cluster). Their 14-hour time limit suits villin; set `--time` on the `sbatch` line for longer runs (a 2600 ns RNase H run takes about 40 hours - all pending the specification of your cluster. I recommend running a single test on the fastest pulling to best asccertain necessary time allocation).
