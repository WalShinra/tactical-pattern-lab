import type { Metadata } from "next";
import { BenchmarksClient } from "@/components/BenchmarksClient";
import {
  buildModelProgressionRows,
  loadAblationsSummary,
  loadPhase1CalibrationCurves,
  loadPhase1Summary,
  loadPhase2Summary,
  loadShapImportance,
} from "@/lib/data";

export const metadata: Metadata = {
  title: "Benchmarks & Ablations",
  description:
    "Interactive 5-fold match-grouped CV comparison across Danger-10s and Next-Action, 10-bin reliability calibration, 4 controlled ablations, and top-15 XGBoost SHAP features.",
};

export default function BenchmarksPage() {
  const phase1 = loadPhase1Summary();
  const phase2 = loadPhase2Summary();
  const phase1CalCurves = loadPhase1CalibrationCurves();
  const ablations = loadAblationsSummary();
  const shap = loadShapImportance().slice(0, 15);

  const rowsByCalibration = {
    raw: buildModelProgressionRows(phase1, phase2, "raw"),
    platt: buildModelProgressionRows(phase1, phase2, "platt"),
    isotonic: buildModelProgressionRows(phase1, phase2, "isotonic"),
  };

  const calibrationCurves = {
    ...phase1CalCurves,
    ...phase2.danger_10s.calibration_curves,
  };

  return (
    <BenchmarksClient
      rowsByCalibration={rowsByCalibration}
      calibrationCurves={calibrationCurves}
      transformerCalAnalysis={
        phase2.danger_10s.models.small_causal_transformer.calibration_analysis
      }
      cnnCalAnalysis={phase2.danger_10s.models.temporal_cnn_1d.calibration_analysis}
      ablations={ablations}
      transformerRawSeedStd={
        phase2.danger_10s.models.small_causal_transformer.seed_mean_std.raw.pr_auc.std
      }
      topShap={shap}
      dangerSamples={phase1.labeling.danger_distribution.total}
      nextActionSamples={phase1.labeling.next_action_distribution.total}
    />
  );
}
