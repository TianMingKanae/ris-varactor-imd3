# Modeling and Suppressing Third-Order Intermodulation in Passive Varactor-Loaded RIS

Simulation code, raw results, and figure scripts for **"Modeling and Suppressing Third-Order Intermodulation in Passive Varactor-Loaded Reconfigurable Intelligent Surfaces"** (Yu-Han Chen, National Yang Ming Chiao Tung University).

> This work has been submitted to the IEEE for possible publication. Copyright may be transferred without notice, after which this version may no longer be accessible. The submitted manuscript is in [`paper/manuscript.pdf`](paper/manuscript.pdf).

All results are from simulation (circuit-level harmonic balance and closed-form Volterra models). No hardware measurement is included.

**License:** MIT (see `LICENSE`).

## Repository layout

- `src/`
  - `circuit.py`: two- and three-node varactor packages with passive baseband bias-feed impedance, closed-form Volterra IMD3 reflection kernel, two-dimensional harmonic-balance (HB) solver, and conversion-matrix probe.
  - `channel.py`: array geometry and channels for the three regimes (self-IMD3, adjacent-channel blocker, victim nulling).
  - `solvers.py`: bias controllers (Amp-Safe, Equal-RX, Backoff, common phase offset, Linear-ACS, Volterra-ACS, HB-LUT) and the tolerance-aware (TA) reverse-bias screen.
- `tests/test_physics_and_solvers.py`: 17 unit tests for the circuit physics and the solvers.
- `experiments/`
  - `run_all.py`: Regimes I to III and the 64-QAM OFDM experiments; writes `results/benchmark_results.json` and `results/curves.npz`.
  - `make_figures.py`: Figs. 2 to 5 and 7 from those results.
  - `o4_robustness_1127.py`, `a3_robustness_1127_raw.py`, `o4_completion_1127.py`: component-spread, CSI-error, and blocker-angle robustness experiments over 30 geometries (`results/o4_*`, `results/a3_*`).
  - `o4_make_fig6_tvt.py`: Fig. 6 from the raw per-geometry rows only (no new HB solves); writes `results/o4_completion_1127/fig6_tvt_values.json`.
  - `o4_make_robustness_fig.py`: a supplementary robustness figure not used in the manuscript.
- `results/`: raw and summary results used in the manuscript.
- `figures/`: generated figures (PDF and PNG). Script prefixes and file names are internal run labels.

| Manuscript | File |
|---|---|
| Fig. 1 | drawn in LaTeX (see `paper/manuscript.pdf`) |
| Fig. 2 | `figures/fig1_unit_cell_physics.pdf` |
| Fig. 3 | `figures/fig2_regime1_self_imd3.pdf` |
| Fig. 4 | `figures/fig3_regime2_blocker_coexistence.pdf` |
| Fig. 5 | `figures/fig4_tvt_regime3.pdf` |
| Fig. 6 | `figures/fig6_tvt_robustness.pdf` |
| Fig. 7 | `figures/fig5_ofdm_64qam_validation.pdf` |

## Reproduction

Tested with Python 3.13.14, NumPy 2.5.1, Matplotlib 3.11.1. Run from the repository root.

```bash
pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python -m unittest -v tests/test_physics_and_solvers.py   # 17 tests
python experiments/run_all.py                              # about 25 min on one core
python experiments/make_figures.py                         # Figs. 2-5 and 7
python experiments/o4_make_fig6_tvt.py                     # Fig. 6 from raw rows
```

The robustness runs (`o4_robustness_1127.py`, `a3_robustness_1127_raw.py`, `o4_completion_1127.py`) run many HB solves per geometry and take much longer; their raw outputs are included under `results/`, so Fig. 6 can be rebuilt without rerunning them. See the docstring at the top of each script for its arguments.

## Citation

```bibtex
@misc{chen2026varactor,
  author       = {Yu-Han Chen},
  title        = {Modeling and Suppressing Third-Order Intermodulation in Passive Varactor-Loaded Reconfigurable Intelligent Surfaces},
  year         = {2026},
  month        = {Dec.},
  howpublished = {Preprint, submitted to IEEE Transactions on Communications},
  url          = {https://tianmingkanae.github.io/ris-varactor-imd3/}
}
```
