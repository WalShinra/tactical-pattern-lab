"""CLI script to download and cache official StatsBomb Open Data JSON files."""

from __future__ import annotations

import argparse
from pathlib import Path

from tactical_lab.config import EURO_2024_SPEC, WC_2022_SPEC
from tactical_lab.data import download_statsbomb_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download official StatsBomb Open Data JSON files and record SHA-256 manifests."
    )
    parser.add_argument(
        "--dataset",
        choices=["wc2022", "euro2024", "all"],
        default="wc2022",
        help=(
            "Competition season to cache. Euro 2024 is reserved strictly for "
            "Phase 3 external transfer."
        ),
    )
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=Path("data/raw/statsbomb"),
        help="Destination directory for cached StatsBomb JSON files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even if cached locally.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = []
    if args.dataset in ("wc2022", "all"):
        specs.append(WC_2022_SPEC)
    if args.dataset in ("euro2024", "all"):
        specs.append(EURO_2024_SPEC)

    for spec in specs:
        print(
            f"Downloading {spec.name} (competition_id={spec.competition_id}, "
            f"season_id={spec.season_id}, expected_matches={spec.expected_matches})..."
        )
        manifest = download_statsbomb_dataset(
            spec=spec,
            raw_data_dir=args.raw_data_dir,
            overwrite=args.overwrite,
        )
        print(
            f"Cached {manifest['match_count']} matches for {spec.name}. "
            f"Matches SHA-256: {manifest['matches_file']['sha256']}"
        )
        if spec.reserved_for_external_test:
            print(
                f"Notice: {spec.name} is marked reserved_for_external_test=True and will not be "
                "loaded by Phase 1 training scripts."
            )


if __name__ == "__main__":
    main()
