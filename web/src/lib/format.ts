function assertFinite(value: number, label: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`Invalid numeric metric for ${label}: ${String(value)}`);
  }
  return value;
}

export function formatFixed(value: number, digits = 4, label = "metric"): string {
  const n = assertFinite(value, label);
  return n.toFixed(digits);
}

export function formatSigned(value: number, digits = 4, label = "delta"): string {
  const n = assertFinite(value, label);
  const sign = n > 0 ? "+" : "";
  return `${sign}${n.toFixed(digits)}`;
}

export function formatInt(value: number, label = "integer"): string {
  const n = assertFinite(value, label);
  return Math.round(n).toLocaleString("en-US");
}

export function formatPercent(value: number, digits = 2, label = "percent"): string {
  const n = assertFinite(value, label);
  return `${(n * 100).toFixed(digits)}%`;
}

export function formatCiInterval(
  point: number,
  low: number,
  high: number,
  pointDigits = 4,
  boundDigits = 3,
): string {
  const p = formatFixed(point, pointDigits, "ci.point");
  const lo = formatFixed(low, boundDigits, "ci.low");
  const hi = formatFixed(high, boundDigits, "ci.high");
  return `${p} [${lo}, ${hi}]`;
}

export function formatMeanStd(mean: number, std: number, digits = 4): string {
  const m = formatFixed(mean, digits, "mean");
  const s = formatFixed(std, digits, "std");
  return `${m} ± ${s}`;
}

export function shortHash(hash: string, length = 12): string {
  if (!hash || typeof hash !== "string") {
    return "unavailable";
  }
  return hash.slice(0, length);
}

export function formatModelName(modelKey: string): string {
  const map: Record<string, string> = {
    last_state_spatial: "Last-State Spatial (k=1)",
    logistic_k8: "Logistic Regression (k=8)",
    xgboost_k8: "XGBoost (k=8)",
    xgboost: "XGBoost (k=8)",
    temporal_cnn_1d: "Temporal CNN 1D",
    small_causal_transformer: "Small Causal Transformer",
  };
  return map[modelKey] ?? modelKey;
}

export function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}
