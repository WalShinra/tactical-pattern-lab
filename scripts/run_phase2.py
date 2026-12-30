"""End-to-end Phase 2 CLI runner on FIFA World Cup 2022 StatsBomb Open Data."""

from __future__ import annotations

import argparse
from pathlib import Path

from tactical_lab.config import Phase2Config
from tactical_lab.phase2 import run_phase2_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 2 PyTorch sequence models (5-fold x 5-seed), calibration, "
            "4 controlled ablations, occlusion explainability, STP, and curated replays."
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
        default=Path("artifacts/phase2"),
        help="Output directory for Phase 2 artifacts.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download FIFA World Cup 2022 JSON files if not already cached.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
        help="Deterministic seeds for 5-fold x N-seed evaluation.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=25,
        help="Maximum training epochs per fold.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Mini-batch size for PyTorch training.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=1000,
        help="Number of match-level bootstrap resamples for 95%% confidence intervals.",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="Optional match limit for quick local smoke runs (omit for all 64 matches).",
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
    config = Phase2Config(
        raw_data_dir=args.raw_data_dir,
        artifacts_dir=args.artifacts_dir,
        seeds=list(args.seeds),
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    run_phase2_pipeline(
        config=config,
        download=args.download,
        max_matches=args.max_matches,
        device=args.device,
        verbose=True,
    )


if __name__ == "__main__":
    main()
