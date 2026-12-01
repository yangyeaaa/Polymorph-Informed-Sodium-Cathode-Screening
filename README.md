# Uncertainty-aware machine learning for sodium-ion cathodes

Code, data and results for the manuscript

> **Uncertainty-Aware Machine Learning for the Prediction and Physics-Constrained Screening of Sodium-Ion Cathodes for Low Volume Change**
> Ye Yang (Ningbo University of Technology) and Yuan Tian (Wuhan University)

The study uses polymorph groups in the Materials Project insertion-electrode records
(electrode pairs with identical discharged and charged compositions but different structures) to

1. estimate a model-independent ceiling on what composition alone can predict for voltage and volume change,
2. benchmark composition- and structure-based models against that ceiling on identical folds,
3. test the epistemic–aleatoric decomposition of a conformal NGBoost ensemble against the observed within-polymorph variance, and
4. screen 813 framework-substituted compositions under oxidation-state and redox-capacity constraints, with CHGNet relaxations and self-consistent convex hulls for the admissible candidates.

## Repository layout

```
.
├── mp_baseline/                 input data and inputs/caches of the GPU stage
│   ├── na_electrodes.csv            416 Na insertion-electrode records from the Materials Project
│   ├── na_structures.pkl            pymatgen structures of the discharged/charged endpoints
│   ├── generated_candidates.csv     813 framework-substituted compositions
│   ├── candidates_all_annotated.csv all 813 with admissibility status and redox-limited capacity
│   ├── candidates_filtered.csv      the 194 admissible candidates with all predicted fields
│   ├── hull_input_v3.csv, hull_input_v4.csv, ranking_meta.json, ehull_relax_cache.json
│   └── screening_shortlist.csv, mlip_validation.csv   (earlier shortlist, kept for comparison)
├── paches/                      model code imported by the benchmark scripts
│   └── utils.py, mini_cgcnn_v2.py, mini_roost_v2.py
├── *.py (repository root)       GPU / CHGNet stage, run from the repository root
├── analysis/                    CPU analysis, run from inside analysis/
│   ├── 00_… 27_….py, uqlib.py       numbered analysis scripts (table below)
│   ├── chgnet/                      CHGNet-stage results as used in the paper, and their analysis scripts
│   └── out/, out_v3/, out_v5/       result tables (CSV/JSON) and out-of-fold predictions
├── figures/                     figures as they appear in the manuscript and its Supporting Information
└── structures/                  CHGNet-relaxed structures (CIF) of candidates and controls
```

`analysis/out*/dataset_365.csv` is the curated dataset: 365 pairs with the polymorph-group id
(`group_id`, `group_size`), chemistry class and dominant transition-metal family.

## Environment

Two conda environments were used (Windows workstation, 4 GB GPU).

* **Analysis / benchmark**: Python ≥ 3.9, `numpy`, `pandas`, `scipy`, `scikit-learn`, `ngboost`,
  `pymatgen`, `matminer`, `matplotlib`, `torch` (MiniCGCNN); ALIGNN from its pip package with a CUDA build of DGL.
* **Interatomic potential**: `chgnet` 0.3, `ase`, `pymatgen`, `mp-api`.

`requirements.txt` lists the packages; the CPU analysis scripts were last re-run with
numpy 2.5, pandas 2.3, scipy 1.18, scikit-learn 1.9, ngboost 0.5.11, pymatgen 2026.10, matminer 0.10.

Scripts that query the Materials Project read the API key from the environment and never from a file:

```
export MP_API_KEY=...        # Linux / macOS
set MP_API_KEY=...           # Windows
```

## Reproducing the results

### 1. CPU analysis (minutes to about an hour; no GPU)

Run from `analysis/`. The result files of every step are already in `out/`, `out_v3/` and `out_v5/`,
so any step can be re-run on its own.

| Script | What it does | Paper |
|---|---|---|
| `00_build_dataset.py ../mp_baseline/na_electrodes.csv out` | filters, polymorph groups, chemistry classes, Magpie features | Section 2.1 |
| `01_polymorph_ceiling.py out` | ICC ceiling with bootstrap intervals, overall and by class | Section 3.1, Fig. 3, Table S2 |
| `26_outlier_sensitivity.py` | sensitivity of the voltage results to entry mp-759090 | Section 3.1, Table S2b |
| `12_benchmark_v3.py` | Random Forest variants on the folds of the GPU benchmark | Section 3.2, Table 2 |
| `10_structure_descriptor_baseline.py`, `24_grouped_descriptor_check.py` | structural descriptor; composition-grouped folds | Section 3.2, SI S3 |
| `02_conformal_decomp_verify.py out_v3` (uses `uqlib.py`) | conformal NGBoost, decomposition, verification against polymorph groups | Section 3.3, Fig. 4, Tables S10–S12 |
| `16_uq_robustness.py` | fold-wise floors, ensemble size | SI S5.4 |
| `03_loco_conformal.py out_v3` | coverage with a transition-metal family withheld | Section 3.3, SI S6 |
| `27_statistical_tests.py out_v3 out out_v5 out_v3/common_356_ids.txt` | paired model comparisons, tests of the aleatoric variance, influence analysis, coverage intervals | SI S9, Tables S27–S30 |
| `05_rebuild_candidates.py ../mp_baseline/na_electrodes.csv ../mp_baseline/generated_candidates.csv out` | admissibility and redox-limited capacity for the 813 compositions | Section 3.4 |
| `19_oxidation_assignment_check.py` | uniqueness of the oxidation-state assignments | SI S7.2 |
| `06_rank_filtered_pool_v3.py out_v3`, `11_pool_pair_aware.py` | uncertainty-aware ranking of the 194 admissible candidates | Section 3.4 |
| `25_unconstrained_reference_check.py` | reference ranking without admissibility constraints (`mp_screen.py`) | SI S7.3 |
| `chgnet/07_chgnet_analysis.py chgnet out`, `13_pool_validation_v3.py` | CHGNet vs Materials Project on the training pairs; strain orderings on the candidate pool | Section 3.5, Fig. 5 |
| `15_hull_v5.py`, `17_structure_level_ranking.py` | gates, hull-checked candidates, structure-level score | Section 3.6, Table 3, Fig. 6 |
| `14_figures_v5.py`, `21_chgnet_calibration_v5.py`, `22_architecture_v5.py`, `23_protocols_v5.py`, `18_graphical_abstract_v5.py` | figures (written to `out_v5/figures/`; the final files are in `../figures/`) | Figs. 1–6, SI figures |

Scripts `04_figures.py`, `06_rank_filtered_pool.py`, `14_figures_v3.py`, `15_hull_v3.py`,
`18_graphical_abstract.py`, `20_workflow_v5.py` and `chgnet/08_…`, `chgnet/09_…` are earlier versions
kept for provenance; the versions listed in the table produce the reported results.

### 2. GPU / CHGNet stage (hours)

Run from the repository root.

```
# benchmark of Table 2 (five fold assignments x three seeds for the graph networks)
python run_multi_split_benchmark.py
python alignn_multi_split.py

# CHGNet against the Materials Project on the training pairs
python chgnet_voltage_calibration.py

# relaxation of the 194 admissible candidates (redox-limited desodiation), with CIF export
python run_chgnet_pool.py --candidates mp_baseline/candidates_filtered.csv --out mp_baseline/chgnet_pool.csv
python cation_ordering_sensitivity.py

# self-consistent CHGNet hull, leave-one-out control, lookup in the Materials Project
python ehull_loo_control.py --n_per_tm 3
python ehull_candidates_v2.py
python ehull_candidates_v3.py
python mp_lookup_candidates.py
```

`chgnet_tools.py` holds the shared functions (relaxation, strain tensors, oxidation-state rules,
redox-limited sodium content, Ewald-ranked desodiation); `python chgnet_tools.py` runs a self-test
that does not need CHGNet. `ehull_candidates_v4.py` is an optional extension (hull check of the
structure-level top twenty) that was not used for the reported results. `generate_candidates.py`
produced `mp_baseline/generated_candidates.csv`.

The outputs of this stage that the paper uses are stored in `analysis/chgnet/`
(`chgnet_calibration.csv`, `chgnet_pool.csv`, `ehull_validation_v2.csv`, `ehull_validation_v3.csv`,
`ehull_loo_control.csv`, `cation_ordering_summary.csv`, `mp_lookup_candidates.csv`) and in
`analysis/out/oof_deep_multisplit.csv` (out-of-fold predictions of the graph networks).

## Data sources and licences

The electrode records and structures were retrieved from the Materials Project
(https://materialsproject.org), whose data are distributed under CC BY 4.0; please cite the
Materials Project when reusing them. The code in this repository is released under the MIT licence
(`LICENSE`).

## Citation

If you use this repository, please cite the manuscript above (reference to be completed on publication).
