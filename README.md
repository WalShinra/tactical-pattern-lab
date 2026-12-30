# tactical-pattern-lab

`tactical_lab` is a Python applied ML and research engineering package implementing Phase 1 (classical baselines), Phase 2 (PyTorch sequential deep learning models), and Phase 3 (frozen-model generalization via Leave-Teams-Out and external transfer to UEFA Euro 2024) of TacticalPatternLab on official StatsBomb Open Data.

## Scope

### Phase 1 (Classical Baselines and Data Audit)
1. Official StatsBomb Open Data ingestion, local caching, coordinate canonicalization into the attacking reference frame of `possession_team_id`, and deterministic pre-training audits with SHA-256 checksums.
2. Strict, non-circular target definitions for:
   - **Task 1 (Primary, binary): Danger-10s**. Predicts whether an eligible open-play event outside the opponent penalty box is followed within `(t, t + 10.0s]` in the same possession and period by a non-penalty Shot or a StatsBomb Carry ending inside the opponent penalty box (`x >= 102`, `18 <= y <= 62`), with right-censoring at period boundaries.
   - **Task 2 (Secondary, 4-class): Next-Action**. Explicit finite-state machine predicting `Pass`, `Carry`, `Shot`, or `Turnover` by scanning forward strictly by event index and stopping at the first terminal transition, while logging excluded `Foul Won`, stoppage, and end-of-period transitions.
3. Strictly causal `k=8` window extraction within the same period and same possession, chronological score differential (`goal_diff_at_t`) computed strictly from prior goals, zero `end_x`/`end_y` leakage for `e_t`, past-only displacements for `e_{t-7}..e_{t-1}`, and exact window parity between tabular features and sequential tensors.
4. Match-grouped 5-fold cross-validation on FIFA World Cup 2022 with internal match-grouped validation splits for probability calibration (raw vs Platt scaling vs Isotonic regression) and F1 threshold selection, plus a deterministic Leave-Teams-Out split generator (4 groups of 8 teams with zero team overlap) prepared for Phase 3.
5. Three classical baselines: Last-State Spatial (`k=1`), Logistic Regression (`k=8`), and XGBoost (`k=8`) with SHAP feature importance export.

### Phase 2 (PyTorch Sequence Models, Ablations, Occlusion, and STP)
1. Exact causal `k=8` sequence tensors (`src/tactical_lab/sequence_data.py`) left-padded with explicit boolean masks, separating categorical token indices (`event_type`, `play_pattern`, `is_possession_team`) from continuous causal features standardized strictly on each fold's training matches.
2. Two PyTorch sequence architectures (`src/tactical_lab/models_sequence.py`):
   - **TemporalCNN1D**: learned categorical embeddings, linear projection, 3 residual dilated causal 1D convolutional blocks (`kernel_size=3`, dilations `1, 2, 4`, `dropout=0.15`), masked last-step pooling, and classification head.
   - **SmallCausalTransformer**: learned categorical embeddings, positional encoding, 2-layer Pre-LN Transformer Encoder (`d_model=64`, `nhead=4`, `dim_feedforward=128`, `dropout=0.15`) with strict causal attention masking, masked last-step readout, and optional export of last-layer descriptive attention weights (explicitly tagged as non-causal).
3. Multi-seed 5-fold evaluation (`src/tactical_lab/phase2.py`) across deterministic seeds `[42, 43, 44, 45, 46]` on FIFA World Cup 2022 for Danger-10s and Next-Action, reporting seed mean +/- std, match-level bootstrap 95% confidence intervals (`B=1,000`), and internal-validation calibration comparisons (`raw` vs `platt` vs `isotonic`).
4. Four controlled ablations on the same Group 5-Fold split comparing XGBoost and the best sequence model side by side: `no_pressure`, `k1_no_history`, `no_spatial`, and `no_tempo_score`.
5. Faithful event-level occlusion for `SmallCausalTransformer`, strict same-possession Sequential Threat Progression (`STP_t = p_hat_t - p_hat_{t-1}`) aggregated by action type (`Pass`, `Carry`, `Recovery`, `Transition`) and by team, and export of 20 curated real Qatar 2022 possession replays (`artifacts/phase2/curated_replays.json`).

### Phase 3 (Frozen-Model Generalization: Leave-Teams-Out and UEFA Euro 2024 Transfer)
1. **Multi-Group Leave-Teams-Out on FIFA World Cup 2022** (`src/tactical_lab/phase3.py`): Evaluates all 5 frozen model families (`last_state_spatial`, `logistic_k8`, `xgboost_k8`, `temporal_cnn_1d`, `small_causal_transformer`) across the 4 documented disjoint team groups (`group_AB`, `group_CD`, `group_EF`, `group_GH`). All matches involving any held-out test team (in possession or as opponent) are strictly excluded from training and internal validation. Scalers, Platt calibration (with raw vs Platt comparison), early stopping, and F1 thresholds are fitted strictly on an internal match-grouped validation split inside each group's training matches. Reports per-group metrics, 4-group mean +/- std, and pooled match-level bootstrap 95% CIs (`B=1,000`).
2. **External Cross-Competition Transfer to UEFA Euro 2024**: Audits all 51 Euro 2024 matches with the identical pre-training audit pipeline (`artifacts/phase3/euro2024_audit.json`), trains all 5 frozen models exclusively on FIFA World Cup 2022 (with 5 seeds and 5-seed ensembles for `TemporalCNN1D` and `SmallCausalTransformer`), and evaluates directly on Euro 2024 with zero retuning, zero scaler fitting, zero calibration fitting, and zero threshold selection on test data.
3. **Team Overlap Stratification, STP, and Curated Replays**: Explicitly documents team overlap between WC 2022 and Euro 2024, reports a stratified Euro 2024 breakdown comparing events from teams that appeared in WC 2022 vs teams absent from WC 2022, computes same-possession Euro 2024 STP (`artifacts/phase3/euro2024_stp_team_profiles.json`), exports 10 curated real Euro 2024 sequences with probabilities, STP, and Transformer event occlusion (`artifacts/phase3/euro2024_curated_replays.json`), and writes `artifacts/phase3/phase3_manifest.json` recording SHA-256 hashes of all 64 WC 2022 + 51 Euro 2024 match files.

## Data Policy

All experiments use 100% real public event data from official StatsBomb Open Data (`statsbomb/open-data` on GitHub). No synthetic or simulated match datasets are generated.

- **FIFA World Cup 2022 (Qatar)**: `competition_id=43`, `season_id=106` (64 matches). Used for Phase 1 and Phase 2 development, 5-fold match-grouped CV, Phase 3 Leave-Teams-Out, and frozen-model training for Euro 2024 transfer.
- **UEFA Euro 2024**: `competition_id=55`, `season_id=282` (51 matches). Used strictly as a zero-tuning external transfer test set in Phase 3; never touched during Phase 1 or Phase 2 development.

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
│   ├── evaluate.py
│   ├── sequence_data.py
│   ├── models_sequence.py
│   ├── explain.py
│   ├── phase2.py
│   └── phase3.py
├── scripts/
│   ├── download_data.py
│   ├── run_phase1.py
│   ├── run_phase2.py
│   └── run_phase3.py
├── notebooks/
│   ├── train_phase1_colab.ipynb
│   ├── train_phase2_colab.ipynb
│   └── train_phase3_colab.ipynb
├── tests/
├── results/
├── data/raw/
└── artifacts/
```

The top-level `results/` directory is tracked in git for lightweight JSON summaries. Raw StatsBomb JSON files, parquet caches, and `.pt` model weights remain gitignored.

## Installation

Python 3.11 or newer is required.

Core and developer dependencies (lightweight CPU CI install):

```bash
pip install -e ".[dev]"
```

With PyTorch for Phase 2 and Phase 3 sequence modeling:

```bash
pip install -e ".[dev,deep]"
```

## Local Usage

Download official StatsBomb Open Data for FIFA World Cup 2022 and UEFA Euro 2024:

```bash
python scripts/download_data.py --dataset all
```

Run Phase 1 (audit, labeling, causal features, classical baselines, calibration, SHAP, bootstrap):

```bash
python scripts/run_phase1.py --download --bootstrap-resamples 1000 --seed 42
```

Run Phase 2 (5-fold x 5-seed sequence models, calibration, 4 ablations, occlusion, STP, replays):

```bash
python scripts/run_phase2.py --download --seeds 42 43 44 45 46 --bootstrap-resamples 1000
```

Run Phase 3 (4-group LTO on WC 2022 + zero-tuning external transfer to UEFA Euro 2024):

```bash
python scripts/run_phase3.py --download --seeds 42 43 44 45 46 --bootstrap-resamples 1000
```

Run linting and unit tests:

```bash
ruff check src scripts tests
pytest
```

## Running on Google Colab

- **Phase 1**: Open `notebooks/train_phase1_colab.ipynb` in Google Colab and run all cells.
- **Phase 2 (GPU)**: Open `notebooks/train_phase2_colab.ipynb` in Google Colab with a GPU runtime (e.g. T4). The notebook clones the repository, installs `.[deep]`, verifies CUDA GPU availability, runs `pytest`, caches FIFA World Cup 2022, executes the full Phase 2 benchmark and ablations, prints comparison tables, and downloads `phase2_artifacts.zip`.
- **Phase 3 (GPU)**: Open `notebooks/train_phase3_colab.ipynb` in Google Colab with a GPU runtime (e.g. T4). The notebook clones the repository, installs `.[deep]`, verifies CUDA GPU availability, runs `pytest`, downloads WC 2022 (64 matches) and Euro 2024 (51 matches), runs 4-group LTO and zero-tuning Euro 2024 transfer, prints summary tables, downloads `phase3_artifacts.zip`, and provides an optional final cell to unassign the GPU cleanly after download.

## License

MIT License. Copyright 2026 Walid Benzineb.