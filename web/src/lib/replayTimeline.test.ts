import { describe, expect, it } from "vitest";
import {
  loadEuro2024CuratedReplays,
  loadEuro2024CuratedReplays360,
  loadWc22CuratedReplays,
  loadWc22CuratedReplays360,
  selectHeroReplay,
  sliceReplay360Data,
} from "./data";
import { buildWebmFilename } from "./exportWebm";
import {
  buildReplayTimeline,
  clampTransitionDuration,
  countReplay360Frames,
  dangerProbabilityCss,
  dangerProbabilityRgb,
  evaluatePlaybackState,
  findPeakOcclusionEvent,
  FRAME_CROSSFADE_SEC,
  lookup360Frame,
  lookupEventPlayer,
  make360EventKey,
  MAX_TRANSITION_SEC,
  MIN_TRANSITION_SEC,
} from "./replayTimeline";

describe("Playback timeline interpolation and 360 lookup helpers", () => {
  const wcReplays = loadWc22CuratedReplays();
  const wc360 = loadWc22CuratedReplays360();
  const euroReplays = loadEuro2024CuratedReplays();
  const euro360 = loadEuro2024CuratedReplays360();
  const heroReplay = selectHeroReplay(wcReplays);

  it("clamps transition durations strictly within [0.4s, 1.6s]", () => {
    expect(clampTransitionDuration(-2)).toBe(MIN_TRANSITION_SEC);
    expect(clampTransitionDuration(0)).toBe(MIN_TRANSITION_SEC);
    expect(clampTransitionDuration(0.15)).toBe(MIN_TRANSITION_SEC);
    expect(clampTransitionDuration(0.95)).toBe(0.95);
    expect(clampTransitionDuration(4.8)).toBe(MAX_TRANSITION_SEC);
    expect(clampTransitionDuration(Number.NaN)).toBe(MIN_TRANSITION_SEC);
  });

  it("builds monotonic timeline segments and interpolates ball + Danger-10s smoothly", () => {
    const timeline = buildReplayTimeline(heroReplay);
    expect(timeline.segments).toHaveLength(heroReplay.events.length);
    expect(timeline.totalDurationSec).toBeGreaterThan(2);

    // Every non-final transition respects [0.4, 1.6] clamp
    for (let i = 0; i < timeline.segments.length - 1; i += 1) {
      expect(timeline.segments[i].durationSec).toBeGreaterThanOrEqual(MIN_TRANSITION_SEC);
      expect(timeline.segments[i].durationSec).toBeLessThanOrEqual(MAX_TRANSITION_SEC);
    }

    // Sample 25 points across timeline and verify monotonicity & finite values
    let prevFrac = -1;
    for (let k = 0; k <= 24; k += 1) {
      const t = (k / 24) * timeline.totalDurationSec;
      const state = evaluatePlaybackState(timeline, t);
      expect(Number.isFinite(state.ballX)).toBe(true);
      expect(Number.isFinite(state.ballY)).toBe(true);
      expect(Number.isFinite(state.dangerProb)).toBe(true);
      expect(state.dangerProb).toBeGreaterThanOrEqual(0);
      expect(state.dangerProb).toBeLessThanOrEqual(1);
      expect(state.fractionalStep).toBeGreaterThanOrEqual(prevFrac - 1e-6);
      prevFrac = state.fractionalStep;
    }

    // Verify cross-fade ramps from 0 to 1 at step boundaries without exceeding 1
    const seg1Start = timeline.stepStartTimes[1];
    const justEntered = evaluatePlaybackState(timeline, seg1Start + 0.02);
    expect(justEntered.stepIdx).toBe(1);
    expect(justEntered.prevStepIdx).toBe(0);
    expect(justEntered.crossfadeAlpha).toBeGreaterThan(0);
    expect(justEntered.crossfadeAlpha).toBeLessThan(1);

    const settled = evaluatePlaybackState(timeline, seg1Start + FRAME_CROSSFADE_SEC + 0.05);
    expect(settled.crossfadeAlpha).toBe(1);
  });

  it("identifies the sequence's peak occlusion event and triggers after crossing it", () => {
    const peak = findPeakOcclusionEvent(heroReplay);
    expect(peak).not.toBeNull();
    if (!peak) return;

    const timeline = buildReplayTimeline(heroReplay);
    const peakTime = timeline.stepStartTimes[peak.stepIdx];

    if (peakTime > 0.05) {
      const before = evaluatePlaybackState(timeline, peakTime - 0.05);
      expect(before.peakOcclusionElapsedSec).toBeNull();
    }
    const after = evaluatePlaybackState(timeline, peakTime + 0.25);
    expect(after.peakOcclusionElapsedSec).not.toBeNull();
    expect(after.peakOcclusionElapsedSec).toBeCloseTo(0.25, 4);
  });

  it("strictly looks up real StatsBomb 360 frames and returns null for absent events", () => {
    const hero360 = sliceReplay360Data(heroReplay, wc360);
    const cov = countReplay360Frames(heroReplay, hero360);
    expect(cov.total).toBe(heroReplay.events.length);
    expect(cov.matched).toBeGreaterThan(0);
    // Hero WC Final sequence has Shot / Goalkeeper steps without 360 frames -> must be strictly null
    const shotEv = heroReplay.events.find((e) => e.event_type === "Shot");
    if (shotEv) {
      const shotFrame = lookup360Frame(hero360, heroReplay.match.match_id, shotEv.event_index);
      expect(shotFrame).toBeNull();
      // Player name is still available from official StatsBomb events JSON
      expect(lookupEventPlayer(hero360, heroReplay.match.match_id, shotEv.event_index)).toBeTruthy();
    }

    // Missing event keys must never fabricate a frame
    expect(lookup360Frame(hero360, 9999999, 1)).toBeNull();
    expect(lookup360Frame(null, heroReplay.match.match_id, heroReplay.events[0].event_index)).toBeNull();
    expect(make360EventKey(3869685, 3963)).toBe("3869685:3963");

    // Verify Euro 2024 360 bank also matches real frames cleanly
    const euroCov = countReplay360Frames(euroReplays[0], euro360);
    expect(euroCov.matched).toBeGreaterThan(0);
    expect(wc360.coverage.matched_frames).toBeGreaterThan(700);
    expect(euro360.coverage.matched_frames).toBeGreaterThan(500);
  });

  it("maps Danger-10s probability smoothly from Emerald to Amber to Signal Red", () => {
    expect(dangerProbabilityRgb(0.05)).toEqual({ r: 4, g: 120, b: 87 });
    expect(dangerProbabilityRgb(0.36)).toEqual({ r: 217, g: 119, b: 6 });
    expect(dangerProbabilityRgb(0.75)).toEqual({ r: 220, g: 38, b: 38 });
    expect(dangerProbabilityCss(0.5, 0.5)).toContain("rgba(");
  });

  it("formats clean WebM download filenames for WC 2022 and Euro 2024 replays", () => {
    expect(buildWebmFilename(heroReplay)).toBe(
      `tactical-replay-wc22-final-poss${heroReplay.possession}.webm`,
    );
    const euroFile = buildWebmFilename(euroReplays[0]);
    expect(euroFile.startsWith("tactical-replay-euro24-")).toBe(true);
    expect(euroFile.endsWith(`.webm`)).toBe(true);
  });
});
