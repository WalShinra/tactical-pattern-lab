"""End-to-end Phase 3 CLI runner: 4-group Leave-Teams-Out and UEFA Euro 2024 transfer."""

from __future__ import annotations

import argparse
from pathlib import Path

from tactical_lab.config import Phase3Config
from tactical_lab.phase3 import run_phase3_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 3 frozen-model generalization: 4-group Leave-Teams-Out on "
            "FIFA World Cup 2022 and zero-tuning external transfer to UEFA Euro 2024."
        )
    )
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=Path("data/raw/statsbomb"),
        help="Directory holding cached StatsBomb Open Data JSON files.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts/phase3"),
        help="Output directory for Phase 3 artifacts.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download FIFA World Cup 2022 (64) and UEFA Euro 2024 (51) files if missing.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
        help="Deterministic seeds for Euro 2024 external transfer sequence ensembles.",
    )
    parser.add_argument(
        "--lto-seed",
        type=int,
        default=42,
        help="Deterministic seed for 4-group Leave-Teams-Out evaluation.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=25,
        help="Frozen maximum training epochs for PyTorch sequence models.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Mini-batch size for PyTorch sequence models.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=1000,
        help="Number of match-level bootstrap resamples for 95%% confidence intervals.",
    )
    parser.add_argument(
        "--curated-replay-count",
        type=int,
        default=10,
        help="Number of real UEFA Euro 2024 possession replays to export with occlusion.",
    )
    parser.add_argument(
        "--max-wc-matches",
        type=int,
        default=None,
        help="Optional WC 2022 match cap for smoke runs (omit for all 64 matches).",
    )
    parser.add_argument(
        "--max-euro-matches",
        type=int,
        default=None,
        help="Optional Euro 2024 match cap for smoke runs (omit for all 51 matches).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional torch device override ('cuda' or 'cpu'). Defaults to CUDA if available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Phase3Config(
        raw_data_dir=args.raw_data_dir,
        artifacts_dir=args.artifacts_dir,
        seeds=list(args.seeds),
        lto_seed=args.lto_seed,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        bootstrap_resamples=args.bootstrap_resamples,
        curated_replay_count=args.curated_replay_count,
    )
    run_phase3_pipeline(
        config=config,
        download=args.download,
        max_wc_matches=args.max_wc_matches,
        max_euro_matches=args.max_euro_matches,
        device=args.device,
        verbose=True,
    )


if __name__ == "__main__":
    main()
