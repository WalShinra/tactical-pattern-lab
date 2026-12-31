export interface BootstrapMetric {
  point_estimate: number;
  bootstrap_mean: number;
  bootstrap_std: number;
  ci_95_low: number;
  ci_95_high: number;
  n_valid_resamples: number;
}

export interface DangerBootstrapSet {
  pr_auc: BootstrapMetric;
  roc_auc: BootstrapMetric;
  brier_score: BootstrapMetric;
  ece: BootstrapMetric;
  f1: BootstrapMetric;
}

export interface NextActionBootstrapSet {
  macro_f1: BootstrapMetric;
  accuracy: BootstrapMetric;
  log_loss: BootstrapMetric;
}

export interface MeanStdEntry {
  mean: number;
  std: number;
  values: number[];
}

export interface ReliabilityBin {
  bin_index: number;
  bin_lower: number;
  bin_upper: number;
  count: number;
  fraction: number;
  mean_predicted_prob: number;
  empirical_positive_rate: number;
  abs_calibration_gap: number;
}

export type CalibrationMethod = "raw" | "platt" | "isotonic";

export interface ShapFeatureEntry {
  rank: number;
  feature: string;
  mean_abs_shap: number;
  std_abs_shap: number;
}

export interface TransitionMatrixRow {
  total: number;
  counts: Record<string, number>;
  proportions: Record<string, number>;
}

export interface LabelingSummary {
  danger_audit: {
    total_events: number;
    eligible_samples: number;
    positive_samples: number;
    negative_samples: number;
    excluded_already_in_penalty_box: number;
    excluded_already_shot: number;
    excluded_non_ball_in_play: number;
    excluded_opponent_event: number;
    excluded_penalty_shootout_period: number;
    excluded_right_censored: number;
    excluded_set_piece_restart: number;
  };
  danger_distribution: {
    total: number;
    positive: number;
    negative: number;
    positive_rate: number;
  };
  next_action_audit: {
    total_events: number;
    labeled_samples: number;
    class_Carry: number;
    class_Pass: number;
    class_Shot: number;
    class_Turnover: number;
    excluded_foul_won: number;
    excluded_stoppage: number;
    ineligible_non_decision_event: number;
    ineligible_opponent_event: number;
    ineligible_penalty_shootout: number;
    ineligible_set_piece_restart: number;
  };
  next_action_distribution: {
    total: number;
    counts: Record<string, number>;
    proportions: Record<string, number>;
  };
  transition_matrix: Record<string, TransitionMatrixRow>;
}

export interface Phase1Summary {
  labeling: LabelingSummary;
  danger_10s: {
    best_calibration_by_model: Record<string, CalibrationMethod>;
    bootstrap_ci: Record<string, Record<CalibrationMethod, DangerBootstrapSet>>;
  };
  next_action: {
    bootstrap_ci: Record<string, NextActionBootstrapSet>;
  };
}

export interface PretrainingAudit {
  dataset_name: string;
  competition_id: number;
  season_id: number;
  match_count: number;
  matches_with_aligned_orientation: number;
  total_events: number;
  total_coordinates_checked: number;
  total_out_of_bounds_coordinates: number;
  total_chronological_order_violations: number;
  total_duplicate_event_indices: number;
  total_possession_non_positive: number;
  total_possession_team_mismatches: number;
  total_possession_unknown_team: number;
  matches_file_sha256: string;
  match_sha256_manifest: Record<string, string>;
}

export interface OutOfBoundsEventRecord {
  match_id: number;
  match_label: string;
  home_team: string;
  away_team: string;
  stage_name: string;
  match_date: string;
  event_id: string;
  event_index: number;
  period: number;
  possession: number;
  minute: number;
  second: number;
  timestamp: string;
  team_name: string;
  player_name: string;
  event_type: string;
  event_subtype: string;
  shot_outcome: string;
  coordinate_field: string;
  raw_x: number;
  raw_y: number;
  violation_reason: string;
  silent_clipping_applied: boolean;
  enters_danger_10s_eligible_set: boolean;
  danger_10s_exclusion_reason: string;
  enters_next_action_eligible_set: boolean;
  next_action_exclusion_reason: string;
  pipeline_handling: string;
}

export interface Euro2024Audit extends PretrainingAudit {
  coordinate_canonicalization_frame: string;
  labeling: LabelingSummary;
  out_of_bounds_events?: OutOfBoundsEventRecord[];
}

export interface CalibrationCurvesMap {
  [modelName: string]: Record<CalibrationMethod, ReliabilityBin[]>;
}

export interface Phase2SequenceDangerModel {
  calibration_analysis: {
    best_oof_method_by_ece: CalibrationMethod;
    best_oof_method_by_pr_auc: CalibrationMethod;
    comparison_note: string;
    internal_validation_means: Record<
      CalibrationMethod,
      { brier_score: number; ece: number; log_loss: number; pr_auc: number }
    >;
  };
  seed_mean_std: Record<
    CalibrationMethod,
    {
      pr_auc: MeanStdEntry;
      roc_auc: MeanStdEntry;
      brier_score: MeanStdEntry;
      ece: MeanStdEntry;
      f1: MeanStdEntry;
      log_loss: MeanStdEntry;
    }
  >;
  primary_seed_bootstrap_ci: Record<CalibrationMethod, DangerBootstrapSet>;
  seed_ensemble_bootstrap_ci: Record<CalibrationMethod, DangerBootstrapSet>;
}

export interface Phase2SequenceNextActionModel {
  seed_mean_std: {
    macro_f1: MeanStdEntry;
    accuracy: MeanStdEntry;
    log_loss: MeanStdEntry;
  };
  primary_seed_bootstrap_ci: NextActionBootstrapSet;
  seed_ensemble_bootstrap_ci: NextActionBootstrapSet;
}

export interface OcclusionLagEntry {
  slot: number;
  lag_from_current: number;
  count: number;
  mean_abs_delta_p: number;
  mean_signed_delta_p: number;
  mean_descriptive_attention: number;
}

export interface OcclusionEventTypeEntry {
  event_type: string;
  count: number;
  mean_abs_delta_p: number;
  mean_signed_delta_p: number;
}

export interface Phase2Summary {
  dataset: string;
  n_matches: number;
  seeds: number[];
  split_seed: number;
  curated_replays_count: number;
  danger_10s: {
    best_sequence_model: string;
    n_samples: number;
    calibration_curves: CalibrationCurvesMap;
    models: Record<string, Phase2SequenceDangerModel>;
  };
  next_action: {
    n_samples: number;
    models: Record<string, Phase2SequenceNextActionModel>;
  };
  stp_overall_summary: {
    overall: StpOverallMetrics;
    by_action_type: Record<string, StpActionStats>;
  };
  transformer_occlusion_summary: {
    n_sequences_analyzed: number;
    occlusion_definition: string;
    descriptive_attention_is_causal_explanation: boolean;
    descriptive_attention_note: string;
    occlusion_vs_descriptive_attention_spearman: {
      mean_spearman_rho: number;
      median_spearman_rho: number;
      n_multievent_sequences: number;
    };
    by_lag: OcclusionLagEntry[];
    by_event_type: OcclusionEventTypeEntry[];
  };
}

export interface AblationModelResult {
  bootstrap_ci: DangerBootstrapSet;
  metrics?: Record<string, number>;
}

export interface AblationDelta {
  delta_pr_auc: number;
  delta_roc_auc: number;
  delta_brier_score: number;
  delta_ece: number;
  delta_f1: number;
}

export interface AblationsSummary {
  task: string;
  seed: number;
  compared_models: string[];
  ablation_descriptions: Record<string, string>;
  results: Record<string, Record<string, AblationModelResult>>;
  deltas_vs_full: Record<string, Record<string, AblationDelta>>;
}

export interface StpOverallMetrics {
  count: number;
  total_eligible_events: number;
  valid_same_possession_transitions: number;
  excluded_boundary_events: number;
  mean_danger_prob: number;
  mean_stp: number;
  median_stp: number;
  std_stp: number;
  positive_stp_rate: number;
}

export interface StpActionStats {
  count: number;
  mean_danger_prob: number;
  mean_stp: number;
  median_stp: number;
  std_stp: number;
  positive_stp_rate: number;
}

export interface TeamStpProfile {
  team_id: number;
  team_name: string;
  matches_played: number;
  n_possessions: number;
  n_stp_transitions: number;
  mean_danger_prob: number;
  max_danger_prob: number;
  mean_stp: number;
  median_stp: number;
  std_stp: number;
  positive_stp_rate: number;
  sum_positive_stp: number;
  by_action_type: Record<string, { count: number; mean_stp: number }>;
}

export interface StpTeamProfilesFile {
  source_model: string;
  source_calibration: string;
  source_seed: number | string;
  stp_definition: string;
  overall: StpOverallMetrics;
  by_action_type: Record<string, StpActionStats>;
  team_profiles: TeamStpProfile[];
}

export interface OcclusionAttributionItem {
  slot: number;
  event_index: number;
  event_type: string;
  delta_p: number;
}

export interface DescriptiveAttentionWeights {
  is_causal_explanation: boolean;
  label: string;
  values: Array<{
    slot: number;
    event_index: number;
    event_type: string;
    weight: number;
  }>;
}

export interface ReplayEvent {
  event_index: number;
  event_type: string;
  play_pattern: string;
  team_id: number;
  team_name: string;
  is_possession_team: boolean;
  minute: number;
  second: number;
  timestamp: string;
  timestamp_seconds: number;
  under_pressure: boolean;
  x: number | null;
  y: number | null;
  end_x: number | null;
  end_y: number | null;
  is_eligible_danger_event: boolean;
  danger_10s_label: number | null;
  calibrated_danger_prob: number | null;
  stp_delta: number | null;
  occlusion_attributions: OcclusionAttributionItem[] | null;
  descriptive_attention_weights: DescriptiveAttentionWeights | null;
}

export interface CuratedReplay {
  replay_id: number;
  evaluation_regime?: string;
  oof_test_fold: number;
  period: number;
  possession: number;
  possession_team_id: number;
  possession_team_name: string;
  play_pattern: string;
  total_events: number;
  eligible_events: number;
  ended_in_danger: boolean;
  peak_danger_prob: number;
  max_stp_delta: number;
  match: {
    match_id: number;
    match_date: string;
    stage_name: string;
    home_team: string;
    away_team: string;
    home_score: number;
    away_score: number;
  };
  events: ReplayEvent[];
}

export interface ReplayIndexItem {
  competition: "wc2022" | "euro2024";
  replay_id: number;
  match_label: string;
  stage_name: string;
  score_label: string;
  possession: number;
  possession_team_name: string;
  play_pattern: string;
  total_events: number;
  eligible_events: number;
  ended_in_danger: boolean;
  peak_danger_prob: number;
  max_stp_delta: number;
  has_shot: boolean;
}

export interface LtoGroupSpec {
  group_name: string;
  test_teams: string[];
  train_teams_count: number;
  n_train_matches: number;
  n_fit_matches: number;
  n_val_matches: number;
  n_test_matches: number;
  n_excluded_bridge_matches: number;
  n_danger_test_samples: number;
  danger_test_positive_rate: number;
  n_next_action_test_samples: number;
}

export interface LtoDangerPerGroup {
  group_name: string;
  n_test_matches: number;
  n_test_samples: number;
  pr_auc: number;
  roc_auc: number;
  brier_score: number;
  ece: number;
  f1: number;
  log_loss: number;
  positive_rate: number;
}

export interface LtoDangerCalibrationBlock {
  per_group: LtoDangerPerGroup[];
  group_mean_std: {
    pr_auc: MeanStdEntry;
    roc_auc: MeanStdEntry;
    brier_score: MeanStdEntry;
    ece: MeanStdEntry;
    f1: MeanStdEntry;
    log_loss: MeanStdEntry;
  };
  pooled_bootstrap_ci: DangerBootstrapSet;
  pooled_reliability_curve: ReliabilityBin[];
}

export interface LtoNextActionPerGroup {
  group_name: string;
  n_test_matches: number;
  n_test_samples: number;
  macro_f1: number;
  accuracy: number;
  log_loss: number;
}

export interface LtoNextActionModelBlock {
  per_group: LtoNextActionPerGroup[];
  group_mean_std: {
    macro_f1: MeanStdEntry;
    accuracy: MeanStdEntry;
    log_loss: MeanStdEntry;
  };
  pooled_bootstrap_ci: NextActionBootstrapSet;
}

export interface EuroDangerTabularCalBlock {
  metrics: {
    pr_auc: number;
    roc_auc: number;
    brier_score: number;
    ece: number;
    f1: number;
    log_loss: number;
  };
  bootstrap_ci: DangerBootstrapSet;
  reliability_curve: ReliabilityBin[];
}

export interface EuroDangerSequenceCalBlock {
  ensemble_metrics: {
    pr_auc: number;
    roc_auc: number;
    brier_score: number;
    ece: number;
    f1: number;
    log_loss: number;
  };
  ensemble_bootstrap_ci: DangerBootstrapSet;
  ensemble_reliability_curve: ReliabilityBin[];
  seed_mean_std: {
    pr_auc: MeanStdEntry;
    roc_auc: MeanStdEntry;
    brier_score: MeanStdEntry;
    ece: MeanStdEntry;
    f1: MeanStdEntry;
    log_loss: MeanStdEntry;
  };
}

export interface EuroNextActionModelBlock {
  metrics?: {
    macro_f1: number;
    accuracy: number;
    log_loss: number;
  };
  bootstrap_ci?: NextActionBootstrapSet;
  ensemble_metrics?: {
    macro_f1: number;
    accuracy: number;
    log_loss: number;
    per_class_f1?: Record<string, number>;
  };
  ensemble_bootstrap_ci?: NextActionBootstrapSet;
  seed_mean_std?: {
    macro_f1: MeanStdEntry;
    accuracy: MeanStdEntry;
    log_loss: MeanStdEntry;
  };
}

export interface StratifiedModelDangerEntry {
  calibration: string;
  metrics: {
    pr_auc: number;
    roc_auc: number;
    brier_score: number;
    ece: number;
    f1: number;
    log_loss: number;
  };
  bootstrap_ci: DangerBootstrapSet;
}

export interface StratifiedModelNextActionEntry {
  metrics: {
    macro_f1: number;
    accuracy: number;
    log_loss: number;
  };
  bootstrap_ci: NextActionBootstrapSet;
}

export interface EuroStratum {
  team_count: number;
  teams: string[];
  danger_10s: {
    n_samples: number;
    n_matches_represented: number;
    positive_rate: number;
    models: Record<string, StratifiedModelDangerEntry>;
  };
  next_action: {
    n_samples: number;
    n_matches_represented: number;
    models: Record<string, StratifiedModelNextActionEntry>;
  };
}

export interface Phase3Summary {
  phase: string;
  zero_tuning_on_held_out_data: boolean;
  euro2024_audit_overview: {
    match_count: number;
    total_events: number;
    total_chronological_order_violations: number;
    total_out_of_bounds_coordinates: number;
    matches_with_aligned_orientation: number;
    danger_distribution: {
      total: number;
      positive: number;
      negative: number;
      positive_rate: number;
    };
    next_action_distribution: {
      total: number;
      counts: Record<string, number>;
      proportions: Record<string, number>;
    };
  };
  leave_teams_out_wc2022: {
    dataset: string;
    n_groups: number;
    n_pooled_test_matches: number;
    lto_seed: number;
    groups: LtoGroupSpec[];
    danger_10s: {
      n_pooled_test_samples: number;
      pooled_positive_rate: number;
      models: Record<
        string,
        {
          primary_calibration: string;
          calibrations: Record<"platt" | "raw", LtoDangerCalibrationBlock>;
        }
      >;
    };
    next_action: {
      n_pooled_test_samples: number;
      models: Record<string, LtoNextActionModelBlock>;
    };
  };
  external_transfer_euro2024: {
    external_test_dataset: {
      dataset_name: string;
      competition_id: number;
      season_id: number;
      n_matches: number;
      n_danger_samples: number;
      n_next_action_samples: number;
    };
    team_overlap: {
      wc2022_team_count: number;
      euro2024_team_count: number;
      overlapping_team_count: number;
      euro2024_only_team_count: number;
      overlapping_teams: string[];
      euro2024_only_teams: string[];
      euro2024_match_composition: {
        total_matches: number;
        both_teams_in_wc2022: { count: number; match_ids: number[] };
        one_team_in_wc2022: { count: number; match_ids: number[] };
        neither_team_in_wc2022: { count: number; match_ids: number[] };
      };
    };
    danger_10s: {
      n_samples: number;
      positive_rate: number;
      models: Record<
        string,
        {
          primary_calibration: string;
          calibrations: Record<
            "platt" | "raw",
            EuroDangerTabularCalBlock | EuroDangerSequenceCalBlock
          >;
        }
      >;
    };
    next_action: {
      n_samples: number;
      models: Record<string, EuroNextActionModelBlock>;
    };
    stratified_breakdown: {
      strata: {
        in_wc2022: EuroStratum;
        absent_from_wc2022: EuroStratum;
      };
    };
    curated_replays_count: number;
  };
}

export interface PhaseManifest {
  phase?: string;
  package_version: string;
  created_at_utc: string;
  git_commit: string;
  python_version: string;
  platform: string;
  library_versions: Record<string, string>;
  data_hashes: Record<string, unknown>;
  metadata?: Record<string, unknown>;
}

export interface ModelProgressionRow {
  id: string;
  label: string;
  windowLabel: string;
  accentHex: string;
  isHighlighted: boolean;
  dangerPrAuc: number;
  dangerCiLow: number;
  dangerCiHigh: number;
  dangerUncertaintyKind: "ci95" | "seed_std";
  dangerSeedStd?: number;
  dangerRocAuc: number;
  dangerBrier: number;
  dangerEce: number;
  dangerF1: number;
  calibrationUsed: CalibrationMethod;
  nextActionMacroF1: number;
  nextActionMacroF1CiLow?: number;
  nextActionMacroF1CiHigh?: number;
  nextActionAccuracy: number;
  nextActionLogLoss: number;
}

export interface SiteGlobalCounts {
  wc22Matches: number;
  wc22Events: number;
  wc22DangerSamples: number;
  wc22NextActionSamples: number;
  euro24Matches: number;
  euro24Events: number;
  euro24DangerSamples: number;
  euro24NextActionSamples: number;
}

/**
 * Compact StatsBomb 360 freeze-frame player tuple in canonical possession-team coordinates:
 * [x, y, teammate_01 (1=attacking/possession team, 0=defending), actor_01, keeper_01]
 */
export type FreezeFramePlayer = [number, number, 0 | 1, 0 | 1, 0 | 1];

export interface StatsBomb360Frame {
  va: Array<[number, number]>;
  ff: FreezeFramePlayer[];
}

export interface CuratedReplays360Coverage {
  replays_total: number;
  replays_with_360: number;
  unique_matches: number;
  total_events: number;
  matched_frames: number;
  missing_frames: number;
  coverage_rate: number;
  standard_actor_checks: number;
  paired_mirrored_frames: number;
  max_standard_actor_error_yards: number;
  max_paired_actor_error_yards: number;
}

export interface CuratedReplays360File {
  dataset: string;
  schema_version: number;
  source: string;
  coordinate_frame: string;
  teammate_frame: string;
  coverage: CuratedReplays360Coverage;
  players: Record<string, string | null>;
  uuids: Record<string, string>;
  frames: Record<string, StatsBomb360Frame | null>;
}

export interface Replay360Data {
  frames: Record<string, StatsBomb360Frame | null>;
  players?: Record<string, string | null>;
}

