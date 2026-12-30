"""End-to-end Phase 1 CLI runner on FIFA World Cup 2022 StatsBomb Open Data."""

from __future__ import annotations

import argparse
from pathlib import Path

from tactical_lab.audit import run_pretraining_audit
from tactical_lab.config import WC_2022_SPEC, Phase1Config
from tactical_lab.data import download_statsbomb_dataset, load_phase1_matches_and_events
from tactical_lab.evaluate import build_experiment_manifest
from tactical_lab.features import build_causal_feature_bundle
from tactical_lab.labeling import export_audit_sequences, label_dataset
from tactical_lab.models_tabular import (
    run_danger_10s_baselines,
    run_next_action_baselines,
    save_phase1_artifacts,
)
from tactical_lab.splits import generate_group_kfold_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 1 audit, labeling, causal features, baselines, "
            "calibration, SHAP, and bootstrap."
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
        default=Path("artifacts/phase1"),
        help="Output directory for Phase 1 artifacts.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download FIFA World Cup 2022 JSON files if not already cached.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=1000,
        help="Number of match-level bootstrap resamples for 95%% confidence intervals.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="Optional match limit for quick local smoke runs (omit for all 64 matches).",
    )
    return parser.parse_args()


def run_phase1_pipeline(
    config: Phase1Config,
    download: bool = False,
    max_matches: int | None = None,
) -> Path:
    """Execute the full Phase 1 pipeline on FIFA World Cup 2022 and write artifacts."""
    if download:
        print("Downloading FIFA World Cup 2022 StatsBomb Open Data (64 matches)...")
        download_statsbomb_dataset(
            spec=WC_2022_SPEC,
            raw_data_dir=config.raw_data_dir,
            base_url=config.statsbomb_base_url,
            timeout=config.request_timeout_seconds,
        )

    print("1/6 Running deterministic pre-training data audit...")
    audit_report = run_pretraining_audit(
        spec=WC_2022_SPEC,
        raw_data_dir=config.raw_data_dir,
        output_path=config.artifacts_dir / "pretraining_audit.json",
        max_matches=max_matches,
    )
    aligned = audit_report.matches_with_aligned_orientation
    print(
        f"    Audited {audit_report.match_count} matches, {audit_report.total_events} events, "
        f"chronological violations={audit_report.total_chronological_order_violations}, "
        f"out-of-bounds coords={audit_report.total_out_of_bounds_coordinates}, "
        f"orientation aligned={aligned}/{audit_report.match_count}."
    )

    print("2/6 Loading canonicalized match event tables...")
    matches_df, events_by_match = load_phase1_matches_and_events(
        raw_data_dir=config.raw_data_dir,
        max_matches=max_matches,
    )

    print("3/6 Generating Danger-10s and Next-Action FSM labels...")
    labeled = label_dataset(
        events_by_match=events_by_match,
        horizon_seconds=config.danger_horizon_seconds,
    )
    danger_df = labeled["danger_df"]
    next_action_df = labeled["next_action_df"]
    print(
        f"    Danger-10s: {labeled['danger_distribution']['total']} eligible samples "
        f"(positive rate={labeled['danger_distribution']['positive_rate']:.4f})."
    )
    print(
        f"    Next-Action: {labeled['next_action_distribution']['total']} labeled samples "
        f"counts={labeled['next_action_distribution']['counts']}."
    )

    export_audit_sequences(
        events_by_match=events_by_match,
        danger_df=danger_df,
        next_action_df=next_action_df,
        output_path=config.artifacts_dir / "audit_100_sequences.json",
        sample_size=config.audit_sample_size,
        window_size=config.window_size,
        random_seed=config.random_seed,
    )

    print("4/6 Building strictly causal k=8 feature bundles...")
    danger_bundle = build_causal_feature_bundle(
        events_by_match=events_by_match,
        labels_df=danger_df,
        window_size=config.window_size,
    )
    next_action_bundle = build_causal_feature_bundle(
        events_by_match=events_by_match,
        labels_df=next_action_df,
        window_size=config.window_size,
    )

    splits = generate_group_kfold_splits(
        match_ids=matches_df["match_id"].to_numpy(),
        n_splits=config.n_splits,
        internal_val_fraction=config.internal_val_fraction,
        random_seed=config.random_seed,
    )

    print("5/6 Training baselines, calibration, SHAP, and match-level bootstrap...")
    danger_results = run_danger_10s_baselines(
        bundle=danger_bundle,
        config=config,
        splits=splits,
    )
    next_action_results = run_next_action_baselines(
        bundle=next_action_bundle,
        config=config,
        splits=splits,
    )

    print("6/6 Writing Phase 1 artifacts and experiment manifest...")
    labeling_summary = {
        "danger_audit": labeled["danger_audit"],
        "danger_distribution": labeled["danger_distribution"],
        "next_action_audit": labeled["next_action_audit"],
        "next_action_distribution": labeled["next_action_distribution"],
        "transition_matrix": labeled["transition_matrix"],
    }
    manifest = build_experiment_manifest(
        config=config,
        matches_file_sha256=audit_report.matches_file_sha256,
        match_sha256_manifest=audit_report.match_sha256_manifest,
        extra_metadata={
            "dataset_name": WC_2022_SPEC.name,
            "competition_id": WC_2022_SPEC.competition_id,
            "season_id": WC_2022_SPEC.season_id,
            "n_matches_used": len(matches_df),
            "danger_feature_count": len(danger_bundle.feature_names),
            "spatial_feature_count": len(danger_bundle.spatial_feature_names),
            "sequence_tensor_shape_danger": list(danger_bundle.sequence_tensor.shape),
        },
        repo_dir=Path.cwd(),
    )

    summary_path = save_phase1_artifacts(
        artifacts_dir=config.artifacts_dir,
        danger_results=danger_results,
        next_action_results=next_action_results,
        labeling_summary=labeling_summary,
        experiment_manifest=manifest,
    )
    print(f"Phase 1 complete. Summary written to {summary_path}")
    return summary_path


def main() -> None:
    args = parse_args()
    config = Phase1Config(
        raw_data_dir=args.raw_data_dir,
        artifacts_dir=args.artifacts_dir,
        bootstrap_resamples=args.bootstrap_resamples,
        random_seed=args.seed,
    )
    run_phase1_pipeline(
        config=config,
        download=args.download,
        max_matches=args.max_matches,
    )


if __name__ == "__main__":
    main()
