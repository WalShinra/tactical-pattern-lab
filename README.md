# TacticalPatternLab

[![CI](https://img.shields.io/github/actions/workflow/status/WalShinra/tactical-pattern-lab/ci.yml?branch=main&label=CI)](https://github.com/WalShinra/tactical-pattern-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Live Observatory](https://img.shields.io/badge/Live%20Observatory-tactical--pattern--lab.pages.dev-047857.svg)](https://tactical-pattern-lab.pages.dev/)

`tactical-pattern-lab` is an anti-leakage benchmark and static web observatory comparing spatial baselines, tabular XGBoost, Temporal CNNs, and Causal Transformers on official StatsBomb Open Data. All experiments run on 234,637 FIFA World Cup 2022 events (64 matches) and evaluate frozen models zero-tuning on 187,924 UEFA Euro 2024 events (51 matches).

**Live Observatory:** [https://tactical-pattern-lab.pages.dev/](https://tactical-pattern-lab.pages.dev/)

![TacticalPatternLab Web Observatory Overview](docs/overview.png)

## Key Results (Phases 1 to 3)

All metrics below are loaded directly from tracked artifacts in `results/phase1/`, `results/phase2/`, and `results/phase3/`. Danger-10s predicts whether an open-play event outside the penalty box is followed within `(t, t + 10.0s]` in the same possession by a non-penalty shot or penalty-box carry entry (WC 2022: 177,854 samples, 7.39% positive; Euro 2024: 142,644 samples, 8.59% positive). Next-Action predicts the next terminal possession decision (`Pass`, `Carry`, `Shot`, or `Turnover`; WC 2022: 109,430 samples; Euro 2024: 89,197 samples).

| Model Family | WC 2022 5-Fold CV Danger PR-AUC (raw OOF) | WC 2022 5-Fold CV Next-Action Macro-F1 | WC 2022 4-Group LTO Danger PR-AUC (Platt, pooled) | Euro 2024 Zero-Tuning Danger PR-AUC (Platt) | Euro 2024 Zero-Tuning Next-Action Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Last-State Spatial (`k=1`) | 0.2508 [0.233, 0.269] | 0.2263 | 0.2529 (4-grp 0.2522 ± 0.0235) | 0.2642 [0.244, 0.286] | 0.2298 |
| Logistic Regression (`k=8`) | 0.2752 [0.259, 0.293] | 0.4874 | 0.2799 (4-grp 0.2809 ± 0.0096) | 0.2916 [0.272, 0.313] | 0.4961 |
| XGBoost (`k=8`) | 0.2800 [0.262, 0.301] | 0.5167 | 0.2751 (4-grp 0.2754 ± 0.0125) | 0.2963 [0.276, 0.320] | 0.5301 |
| Temporal CNN 1D (`k=8`, 5-seed ens) | 0.2800 [0.263, 0.301] | 0.5152 (mean 0.5204 ± 0.0041) | 0.2741 (4-grp 0.2756 ± 0.0071) | 0.3005 [0.279, 0.324] | 0.5328 |
| Small Causal Transformer (`k=8`, 5-seed ens) | **0.2838** [0.265, 0.305] | **0.5210** (mean 0.5209 ± 0.0028) | **0.2804** (4-grp 0.2825 ± 0.0041) | 0.2982 [0.276, 0.322] | 0.5328 |

### Protocol and Diagnostic Highlights

- **Leave-Teams-Out protocol (4 disjoint 8-team groups on WC 2022):** Held-out teams are entirely absent from training and internal validation. All matches involving any held-out team are excluded from the training pool.
- **Calibration:** Platt scaling on the 5-seed Transformer reaches ECE `0.0021` on WC 2022 OOF and `0.0018` on Euro 2024 zero-tuning transfer, outperforming Isotonic regression on single-seed OOF PR-AUC and ECE.
- **Attention vs Event Occlusion (Phase 2):** Across `924` multi-event sequences, mean Spearman rank correlation between last-layer descriptive attention and faithful leave-one-event-out occlusion `|Δp|` is `ρ = 0.188` (median `0.238`). Occlusion impact at lag 0 is `4.5x` lag 1, while descriptive attention peaks at lag 1. Attention is reported as descriptive only.
- **Single-seed ablations (seed 42):** Removing spatial geometry drops Transformer Danger-10s PR-AUC by `-0.1394` (far above the 5-seed Transformer SD of `±0.0025`), whereas small positive deltas from dropping pressure (`+0.0013`) or tempo/score state (`+0.0028`) fall within ~1 SD of seed variance.
- **Data integrity (no silent clipping):** Every raw StatsBomb match file (64 WC 2022 + 51 Euro 2024) is SHA-256 verified. On Euro 2024, 1 of 286,530 checked coordinates lies outside `[0, 120] x [0, 80]` (match `3938638`, Romania 3-0 Ukraine, direct corner shot at `38:43`, raw `(120.1, 0.8)`). It is kept unclipped, excluded from both eligible sample sets, and documented in `results/phase3/euro2024_audit.json`.

## Reproduction

### Python Pipeline (Python 3.11+)

```bash
# Core and dev dependencies (CPU CI)
pip install -e ".[dev]"

# Optional PyTorch dependencies for Phase 2 and Phase 3 sequence models
pip install -e ".[dev,deep]"

# Download official StatsBomb Open Data (WC 2022 + Euro 2024)
python scripts/download_data.py --dataset all

# Run Phases 1, 2, and 3
python scripts/run_phase1.py --download --bootstrap-resamples 1000 --seed 42
python scripts/run_phase2.py --download --seeds 42 43 44 45 46 --bootstrap-resamples 1000
python scripts/run_phase3.py --download --seeds 42 43 44 45 46 --bootstrap-resamples 1000

# Lint and unit tests
ruff check src scripts tests
pytest
```

GPU notebooks for reproducing each phase on Google Colab are included in `notebooks/train_phase1_colab.ipynb`, `notebooks/train_phase2_colab.ipynb`, and `notebooks/train_phase3_colab.ipynb`.

### Web Observatory Static Build (Node.js 22+)

The Next.js static site reads exclusively from the tracked JSON artifacts in `results/` via `web/scripts/sync-data.mjs`, including real coordinate-aligned StatsBomb 360 freeze-frames (`results/phase2/curated_replays_360.json` and `results/phase3/euro2024_curated_replays_360.json`) powering the 60 fps animated tactical pitch canvas on `/` and `/replays/` and client-side 1280×720 HD WebM clip export.

```bash
# Optional: refresh StatsBomb 360 freeze-frame overlays for the 30 curated replays
python scripts/fetch_360_replays.py

cd web
npm ci
npm test
npm run typecheck
npm run lint
npm run build
```

The static HTML export is written to `web/out/` across all 5 routes (`/`, `/benchmarks/`, `/replays/`, `/generalization/`, `/methodology/`).

## Repository Layout

```text
tactical-pattern-lab/
├── .github/workflows/ci.yml
├── docs/
│   └── overview.png
├── notebooks/
│   ├── train_phase1_colab.ipynb
│   ├── train_phase2_colab.ipynb
│   └── train_phase3_colab.ipynb
├── results/
│   ├── phase1/
│   ├── phase2/
│   └── phase3/
├── scripts/
│   ├── download_data.py
│   ├── fetch_360_replays.py
│   ├── run_phase1.py
│   ├── run_phase2.py
│   └── run_phase3.py
├── src/tactical_lab/
│   ├── audit.py
│   ├── config.py
│   ├── data.py
│   ├── evaluate.py
│   ├── explain.py
│   ├── features.py
│   ├── labeling.py
│   ├── models_sequence.py
│   ├── models_tabular.py
│   ├── phase2.py
│   ├── phase3.py
│   ├── sequence_data.py
│   └── splits.py
├── tests/
├── web/
│   ├── scripts/sync-data.mjs
│   └── src/
│       ├── app/
│       ├── components/
│       └── lib/
├── LICENSE
├── pyproject.toml
└── README.md
```

Tracked `results/` contains lightweight JSON summaries only. Raw StatsBomb JSON caches (`data/raw/`), `.pt` checkpoints, and `artifacts/` remain gitignored.

## License

MIT License. Copyright 2026 Walid Benzineb.