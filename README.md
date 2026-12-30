# tactical-pattern-lab

`tactical_lab` is a Python applied ML and research engineering package implementing Phase 1 of TacticalPatternLab on official StatsBomb Open Data.

## Scope

Phase 1 covers:
1. Official StatsBomb Open Data ingestion, local caching, coordinate canonicalization into the attacking reference frame of `possession_team_id`, and deterministic pre-training audits with SHA-256 checksums.
2. Strict, non-circular target definitions for:
   - **Task 1 (Primary, binary): Danger-10s**. Predicts whether an eligible open-play event outside the opponent penalty box is followed within `(t, t + 10.0s]` in the same possession and period by a non-penalty Shot or a StatsBomb Carry ending inside the opponent penalty box (`x >= 102`, `18 <= y <= 62`), with right-censoring at period boundaries.
   - **Task 2 (Secondary, 4-class): Next-Action**. Explicit finite-state machine predicting `Pass`, `Carry`, `Shot`, or `Turnover` by scanning forward strictly by event index and stopping at the first terminal transition, while logging excluded `Foul Won`, stoppage, and end-of-period transitions.
3. Strictly causal `k=8` window extraction within the same period and same possession, chronological score differential (`goal_diff_at_t`) computed strictly from prior goals, zero `end_x`/`end_y` leakage for `e_t`, past-only displacements for `e_{t-7}..e_{t-1}`, and exact window parity between tabular features and sequential tensors.
4. Match-grouped 5-fold cross-validation on FIFA World Cup 2022 with internal match-grouped validation splits for probability calibration (raw vs Platt scaling vs Isotonic regression) and F1 threshold selection, plus a deterministic Leave-Teams-Out split generator (4 groups of 8 teams with zero team overlap) prepared for Phase 3.
5. Three classical baselines:
   - Last-State Spatial Baseline (`k=1` logistic model: distance to goal, angle to goal, pitch zone, `goal_diff_at_t`).
   - Logistic Regression (`k=8` aggregated causal window features).
   - XGBoost (`k=8` aggregated causal window features) with SHAP feature importance export.
6. Evaluation reporting PR-AUC (primary), ROC-AUC, Brier Score, ECE (10 equal-width bins over `[0, 1]`), F1 at validation-selected thresholds, per-match metrics, 95% confidence intervals via match-level cluster bootstrap (`B=1,000` match resamples), reliability curves, and experiment manifests.

## Data Policy

All experiments use 100% real public event data from official StatsBomb Open Data (`statsbomb/open-data` on GitHub). No synthetic or simulated match datasets are generated.

- **FIFA World Cup 2022 (Qatar)**: `competition_id=43`, `season_id=106` (64 matches). Used for Phase 1 development and 5-fold match-grouped CV.
- **UEFA Euro 2024**: `competition_id=55`, `season_id=282` (51 matches). Reserved strictly for Phase 3 external transfer evaluation; `load_matches_metadata` blocks loading it during Phase 1 model selection.

## Repository Layout

```text
tactical-pattern-lab/
├── .github/workflows/ci.yml
├── pyproject.toml
├── LICENSE
├── README.md
├── src/tactical_lab/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── audit.py
│   ├── labeling.py
│   ├── features.py
│   ├── splits.py
│   ├── models_tabular.py
│   └── evaluate.py
├── scripts/
│   ├── download_data.py
│   └── run_phase1.py
├── notebooks/
│   └── train_phase1_colab.ipynb
├── tests/
├── data/raw/
└── artifacts/phase1/
```

## Installation

Python 3.11 or newer is required.

```bash
pip install -e ".[dev]"
```

## Local Usage

Download official StatsBomb Open Data for FIFA World Cup 2022:

```bash
python scripts/download_data.py --dataset wc2022
```

Run the full Phase 1 pipeline (audit, labeling, causal features, 5-fold CV, calibration, SHAP, match-level bootstrap):

```bash
python scripts/run_phase1.py --download --bootstrap-resamples 1000 --seed 42
```

Run linting and anti-leakage unit tests:

```bash
ruff check src scripts tests
pytest
```

## Running Phase 1 on Google Colab

1. Open `notebooks/train_phase1_colab.ipynb` in Google Colab (or upload it directly from GitHub).
2. Run all cells in order. The notebook clones the repository, installs `tactical_lab`, runs the unit test suite, downloads FIFA World Cup 2022 from StatsBomb Open Data, executes the pre-training audit, trains and calibrates all three Phase 1 baselines, exports SHAP importances and `audit_100_sequences.json`, and packages `artifacts/phase1/` into `phase1_artifacts.zip`.

## License

MIT License. Copyright 2026 Walid Benzineb.