"""Configuration models and geometry constants for TacticalPatternLab."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# StatsBomb standard pitch geometry (yards).
PITCH_LENGTH: float = 120.0
PITCH_WIDTH: float = 80.0
GOAL_X: float = 120.0
GOAL_Y: float = 40.0
GOAL_POST_LEFT_Y: float = 36.0
GOAL_POST_RIGHT_Y: float = 44.0

# Opponent penalty box in attacking frame (attacking toward x = 120).
PENALTY_BOX_X_MIN: float = 102.0
PENALTY_BOX_Y_MIN: float = 18.0
PENALTY_BOX_Y_MAX: float = 62.0

STATSBOMB_OPEN_DATA_BASE_URL: str = (
    "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
)


class DatasetSpec(BaseModel):
    """Specification for an official StatsBomb Open Data competition season."""

    name: str
    competition_id: int
    season_id: int
    expected_matches: int
    reserved_for_external_test: bool = False


WC_2022_SPEC = DatasetSpec(
    name="fifa_world_cup_2022",
    competition_id=43,
    season_id=106,
    expected_matches=64,
    reserved_for_external_test=False,
)

EURO_2024_SPEC = DatasetSpec(
    name="uefa_euro_2024",
    competition_id=55,
    season_id=282,
    expected_matches=51,
    reserved_for_external_test=True,
)


class Phase1Config(BaseModel):
    """Configuration for the Phase 1 data, feature, modeling, and evaluation pipeline."""

    raw_data_dir: Path = Field(default=Path("data/raw/statsbomb"))
    artifacts_dir: Path = Field(default=Path("artifacts/phase1"))
    statsbomb_base_url: str = Field(default=STATSBOMB_OPEN_DATA_BASE_URL)
    window_size: int = Field(default=8, ge=1, le=32)
    danger_horizon_seconds: float = Field(default=10.0, gt=0.0)
    n_splits: int = Field(default=5, ge=2, le=10)
    internal_val_fraction: float = Field(default=0.2, gt=0.05, lt=0.5)
    ece_bins: int = Field(default=10, ge=2, le=50)
    bootstrap_resamples: int = Field(default=1000, ge=10)
    random_seed: int = Field(default=42)
    calibration_methods: list[Literal["raw", "platt", "isotonic"]] = Field(
        default_factory=lambda: ["raw", "platt", "isotonic"]
    )
    audit_sample_size: int = Field(default=100, ge=1)
    request_timeout_seconds: float = Field(default=30.0, gt=0.0)
    xgb_n_estimators: int = Field(default=250, ge=10)
    xgb_n_jobs: int = Field(default=4, ge=1)


class Phase2Config(BaseModel):
    """Configuration for Phase 2 PyTorch sequence models, ablations, explainability, and STP."""

    raw_data_dir: Path = Field(default=Path("data/raw/statsbomb"))
    artifacts_dir: Path = Field(default=Path("artifacts/phase2"))
    statsbomb_base_url: str = Field(default=STATSBOMB_OPEN_DATA_BASE_URL)
    window_size: int = Field(default=8, ge=1, le=32)
    danger_horizon_seconds: float = Field(default=10.0, gt=0.0)
    n_splits: int = Field(default=5, ge=2, le=10)
    internal_val_fraction: float = Field(default=0.2, gt=0.05, lt=0.5)
    split_seed: int = Field(default=42)
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44, 45, 46])
    ece_bins: int = Field(default=10, ge=2, le=50)
    bootstrap_resamples: int = Field(default=1000, ge=10)
    calibration_methods: list[Literal["raw", "platt", "isotonic"]] = Field(
        default_factory=lambda: ["raw", "platt", "isotonic"]
    )
    batch_size: int = Field(default=512, ge=8)
    max_epochs: int = Field(default=25, ge=1)
    early_stopping_patience: int = Field(default=5, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    dropout: float = Field(default=0.15, ge=0.0, lt=0.9)
    d_model: int = Field(default=64, ge=8)
    nhead: int = Field(default=4, ge=1)
    dim_feedforward: int = Field(default=128, ge=16)
    num_transformer_layers: int = Field(default=2, ge=1)
    cnn_channels: int = Field(default=64, ge=8)
    cnn_kernel_size: int = Field(default=3, ge=2)
    cnn_dilations: tuple[int, ...] = Field(default=(1, 2, 4))
    use_amp: bool = Field(default=True)
    num_workers: int = Field(default=0, ge=0)
    xgb_n_estimators: int = Field(default=250, ge=10)
    xgb_n_jobs: int = Field(default=4, ge=1)
    curated_replay_count: int = Field(default=20, ge=1)
    occlusion_max_sequences: int = Field(default=1000, ge=1)
    request_timeout_seconds: float = Field(default=30.0, gt=0.0)


class Phase3Config(BaseModel):
    """Configuration for Phase 3 frozen-model generalization and Euro 2024 transfer."""

    raw_data_dir: Path = Field(default=Path("data/raw/statsbomb"))
    artifacts_dir: Path = Field(default=Path("artifacts/phase3"))
    statsbomb_base_url: str = Field(default=STATSBOMB_OPEN_DATA_BASE_URL)
    window_size: int = Field(default=8, ge=1, le=32)
    danger_horizon_seconds: float = Field(default=10.0, gt=0.0)
    internal_val_fraction: float = Field(default=0.2, gt=0.05, lt=0.5)
    split_seed: int = Field(default=42)
    lto_seed: int = Field(default=42)
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44, 45, 46])
    ece_bins: int = Field(default=10, ge=2, le=50)
    bootstrap_resamples: int = Field(default=1000, ge=10)
    calibration_methods: list[Literal["raw", "platt"]] = Field(
        default_factory=lambda: ["raw", "platt"]
    )
    # Frozen Phase 2 sequence model hyperparameters (zero retuning in Phase 3).
    batch_size: int = Field(default=1024, ge=8)
    max_epochs: int = Field(default=25, ge=1)
    early_stopping_patience: int = Field(default=5, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    dropout: float = Field(default=0.15, ge=0.0, lt=0.9)
    d_model: int = Field(default=64, ge=8)
    nhead: int = Field(default=4, ge=1)
    dim_feedforward: int = Field(default=128, ge=16)
    num_transformer_layers: int = Field(default=2, ge=1)
    cnn_channels: int = Field(default=64, ge=8)
    cnn_kernel_size: int = Field(default=3, ge=2)
    cnn_dilations: tuple[int, ...] = Field(default=(1, 2, 4))
    use_amp: bool = Field(default=True)
    num_workers: int = Field(default=0, ge=0)
    # Frozen Phase 1 tabular model hyperparameters (zero retuning in Phase 3).
    xgb_n_estimators: int = Field(default=250, ge=10)
    xgb_n_jobs: int = Field(default=4, ge=1)
    curated_replay_count: int = Field(default=10, ge=1)
    request_timeout_seconds: float = Field(default=30.0, gt=0.0)

