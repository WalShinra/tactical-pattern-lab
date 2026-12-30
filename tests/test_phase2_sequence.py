"""Unit tests for Phase 2 causal sequence tensors, PyTorch models, scaler, STP, and occlusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tactical_lab.config import Phase2Config
from tactical_lab.data import parse_match_events
from tactical_lab.explain import (
    aggregate_stp_profiles,
    compute_sequential_threat_progression,
    compute_transformer_occlusion,
)
from tactical_lab.features import build_causal_feature_bundle
from tactical_lab.sequence_data import (
    ABLATION_NAMES,
    CATEGORICAL_VOCAB_SIZES,
    CONTINUOUS_STEP_FEATURES,
    PAD_TOKEN_ID,
    CausalSequenceScaler,
    apply_sequence_ablation,
    build_sequence_dataset,
    filter_tabular_ablation_columns,
)
from tests.conftest import make_sb_event


def _build_fixture_match(
    match_id: int,
    home_team: str = "Team A",
    away_team: str = "Team B",
    home_id: int = 100,
    away_id: int = 200,
) -> pd.DataFrame:
    """Build a small StatsBomb-schema match covering Danger-10s and all 4 Next-Action classes."""
    raw = []
    idx = 1
    sec = 10

    def t_str(s: int) -> str:
        return f"00:{s // 60:02d}:{s % 60:02d}.000"

    for p_num in range(1, 7):
        is_danger = (p_num % 2) == 1
        start_x = 80.0 if is_danger else 35.0
        pp = "From Counter" if p_num == 3 else "Regular Play"
        tid = home_id if (p_num % 2) == 1 else away_id
        tname = home_team if tid == home_id else away_team

        raw.append(
            make_sb_event(
                index=idx,
                timestamp=t_str(sec),
                minute=sec // 60,
                second=sec % 60,
                possession=p_num,
                possession_team_id=tid,
                possession_team_name=tname,
                team_id=tid,
                team_name=tname,
                event_type="Ball Recovery",
                play_pattern=pp,
                location=[start_x - 5.0, 38.0],
            )
        )
        idx += 1
        sec += 1
        raw.append(
            make_sb_event(
                index=idx,
                timestamp=t_str(sec),
                minute=sec // 60,
                second=sec % 60,
                possession=p_num,
                possession_team_id=tid,
                possession_team_name=tname,
                team_id=tid,
                team_name=tname,
                event_type="Pass",
                play_pattern=pp,
                location=[start_x, 40.0],
                end_location=[start_x + 8.0, 42.0],
                under_pressure=(p_num % 3 == 0),
            )
        )
        idx += 1
        sec += 2
        raw.append(
            make_sb_event(
                index=idx,
                timestamp=t_str(sec),
                minute=sec // 60,
                second=sec % 60,
                possession=p_num,
                possession_team_id=tid,
                possession_team_name=tname,
                team_id=tid,
                team_name=tname,
                event_type="Carry",
                play_pattern=pp,
                location=[start_x + 8.0, 42.0],
                end_location=[105.0 if is_danger else start_x + 12.0, 40.0],
            )
        )
        idx += 1
        sec += 2
        if is_danger:
            raw.append(
                make_sb_event(
                    index=idx,
                    timestamp=t_str(sec),
                    minute=sec // 60,
                    second=sec % 60,
                    possession=p_num,
                    possession_team_id=tid,
                    possession_team_name=tname,
                    team_id=tid,
                    team_name=tname,
                    event_type="Shot",
                    play_pattern=pp,
                    location=[105.0, 40.0],
                    shot_type="Open Play",
                    shot_outcome="Saved",
                )
            )
            idx += 1
            sec += 3
        else:
            raw.append(
                make_sb_event(
                    index=idx,
                    timestamp=t_str(sec),
                    minute=sec // 60,
                    second=sec % 60,
                    possession=p_num,
                    possession_team_id=tid,
                    possession_team_name=tname,
                    team_id=tid,
                    team_name=tname,
                    event_type="Pass",
                    play_pattern=pp,
                    location=[start_x + 12.0, 40.0],
                    end_location=[start_x + 15.0, 45.0],
                )
            )
            idx += 1
            sec += 2
            raw.append(
                make_sb_event(
                    index=idx,
                    timestamp=t_str(sec),
                    minute=sec // 60,
                    second=sec % 60,
                    possession=p_num,
                    possession_team_id=tid,
                    possession_team_name=tname,
                    team_id=tid,
                    team_name=tname,
                    event_type="Dispossessed",
                    play_pattern=pp,
                    location=[start_x + 15.0, 45.0],
                )
            )
            idx += 1
            sec += 3

    raw.append(
        make_sb_event(
            index=idx,
            timestamp="00:45:00.000",
            minute=45,
            second=0,
            possession=7,
            event_type="Half End",
        )
    )
    return parse_match_events(raw, match_id=match_id)


def test_sequence_builder_parity_zero_end_leakage_and_ablations() -> None:
    """Verify exact Phase 1 alignment, zero e_t end_x/end_y leakage, and all 4 ablations."""
    raw_base = [
        make_sb_event(
            index=1,
            timestamp="00:01:00.000",
            possession=1,
            event_type="Pass",
            location=[30.0, 40.0],
            end_location=[50.0, 45.0],
        ),
        make_sb_event(
            index=2,
            timestamp="00:01:02.000",
            possession=1,
            event_type="Carry",
            location=[50.0, 45.0],
            end_location=[62.0, 38.0],
        ),
        make_sb_event(
            index=3,
            timestamp="00:01:04.000",
            possession=1,
            event_type="Pass",
            location=[62.0, 38.0],
            end_location=[85.0, 40.0],
        ),
    ]
    raw_mut = list(raw_base)
    raw_mut[2] = make_sb_event(
        index=3,
        timestamp="00:01:04.000",
        possession=1,
        event_type="Pass",
        location=[62.0, 38.0],
        end_location=[9999.0, -9999.0],
    )

    df_base = parse_match_events(raw_base, match_id=10)
    df_mut = parse_match_events(raw_mut, match_id=10)
    anchors = pd.DataFrame([{"match_id": 10, "row_position": 2, "event_index": 3, "danger_10s": 0}])

    fb_base = build_causal_feature_bundle({10: df_base}, anchors, window_size=8)
    ds_base = build_sequence_dataset({10: df_base}, anchors, task="danger_10s", window_size=8)
    ds_mut = build_sequence_dataset({10: df_mut}, anchors, task="danger_10s", window_size=8)

    np.testing.assert_array_equal(ds_base.continuous, ds_mut.continuous)
    np.testing.assert_array_equal(ds_base.categorical, ds_mut.categorical)
    np.testing.assert_array_equal(ds_base.mask, ds_mut.mask)
    np.testing.assert_array_equal(ds_base.mask, fb_base.sequence_mask)

    # Padded slots must strictly hold 0.0 continuous and PAD_TOKEN_ID categorical.
    pad_slots = ~ds_base.mask
    assert np.all(ds_base.continuous[pad_slots] == 0.0)
    assert np.all(ds_base.categorical[pad_slots] == PAD_TOKEN_ID)
    assert np.all(ds_base.categorical[ds_base.mask] >= 1)

    # Verify all 4 controlled ablations drop the exact intended features / window steps.
    for abl in ABLATION_NAMES:
        abl_ds = apply_sequence_ablation(ds_base, abl)
        abl_tab_cols = filter_tabular_ablation_columns(fb_base.feature_names, abl)
        assert len(abl_tab_cols) < len(fb_base.feature_names)
        if abl == "k1_no_history":
            assert abl_ds.window_size == 1
            assert abl_ds.continuous.shape[1] == 1
            assert all(c.startswith("cur_") for c in abl_tab_cols)
        elif abl == "no_pressure":
            assert "under_pressure" not in abl_ds.continuous_feature_names
            assert "cur_under_pressure" not in abl_tab_cols
        elif abl == "no_spatial":
            assert "x" not in abl_ds.continuous_feature_names
            assert "dist_to_goal" not in abl_ds.continuous_feature_names
            assert "cur_dist_to_goal" not in abl_tab_cols
            assert "cur_zone_0" not in abl_tab_cols
        elif abl == "no_tempo_score":
            for col in ("delta_t", "poss_elapsed_sec", "match_minute", "goal_diff_at_t"):
                assert col not in abl_ds.continuous_feature_names
            assert "cur_goal_diff_at_t" not in abl_tab_cols


def test_zero_scaler_leakage_across_folds() -> None:
    """Outliers in validation or test folds must not alter fold training scaler statistics."""
    rng = np.random.default_rng(7)
    n_fit, n_val, n_test = 40, 15, 15
    seq_len, n_cont = 8, len(CONTINUOUS_STEP_FEATURES)

    fit_cont = rng.normal(loc=2.0, scale=1.5, size=(n_fit, seq_len, n_cont)).astype(np.float32)
    val_cont = rng.normal(loc=2.0, scale=1.5, size=(n_val, seq_len, n_cont)).astype(np.float32)
    test_cont = rng.normal(loc=2.0, scale=1.5, size=(n_test, seq_len, n_cont)).astype(np.float32)

    # Left-padded masks (varying valid lengths 1..8).
    def _make_mask(n: int) -> np.ndarray:
        m = np.zeros((n, seq_len), dtype=np.bool_)
        for i in range(n):
            valid_len = (i % seq_len) + 1
            m[i, seq_len - valid_len :] = True
        return m

    fit_mask = _make_mask(n_fit)
    val_mask = _make_mask(n_val)
    test_mask = _make_mask(n_test)

    fit_cont[~fit_mask] = 0.0
    val_cont[~val_mask] = 0.0
    test_cont[~test_mask] = 0.0

    fit_mids = np.array([1, 2] * (n_fit // 2), dtype=np.int64)
    val_mids = np.full(n_val, 3, dtype=np.int64)
    test_mids = np.full(n_test, 4, dtype=np.int64)

    scaler_clean = CausalSequenceScaler()
    fit_scaled_clean = scaler_clean.fit_transform(fit_cont, fit_mask, match_ids=fit_mids)
    scaler_clean.assert_disjoint_from(val_mids)
    scaler_clean.assert_disjoint_from(test_mids)

    # Inject extreme values into validation/test and refit strictly on fit fold.
    val_corrupted = val_cont.copy()
    test_corrupted = test_cont.copy()
    val_corrupted[val_mask] = 1e6
    test_corrupted[test_mask] = -1e6

    scaler_refit = CausalSequenceScaler()
    fit_scaled_refit = scaler_refit.fit_transform(fit_cont, fit_mask, match_ids=fit_mids)

    np.testing.assert_array_equal(scaler_clean.mean_, scaler_refit.mean_)
    np.testing.assert_array_equal(scaler_clean.std_, scaler_refit.std_)
    np.testing.assert_array_equal(fit_scaled_clean, fit_scaled_refit)

    # Padded positions must remain strictly 0.0 after standardization.
    assert np.all(fit_scaled_clean[~fit_mask] == 0.0)
    val_scaled = scaler_clean.transform(val_corrupted, val_mask)
    assert np.all(val_scaled[~val_mask] == 0.0)

    # Disjointness check must raise if a training match_id appears in evaluation matches.
    with pytest.raises(ValueError, match="Scaler leakage detected"):
        scaler_clean.assert_disjoint_from(np.array([2, 4], dtype=np.int64))


def test_stp_strict_same_possession_and_stoppage_boundary_isolation() -> None:
    """STP must only compute p_t - p_{t-1} within the same possession with no stoppages."""
    raw = [
        # Period 1, Possession 1: two consecutive open-play events (valid STP = 0.25 - 0.10 = +0.15)
        make_sb_event(
            index=1,
            period=1,
            timestamp="00:01:00.000",
            possession=1,
            possession_team_id=100,
            team_id=100,
            event_type="Pass",
            location=[40.0, 40.0],
        ),
        make_sb_event(
            index=2,
            period=1,
            timestamp="00:01:02.000",
            possession=1,
            possession_team_id=100,
            team_id=100,
            event_type="Carry",
            location=[60.0, 40.0],
        ),
        # Intervening stoppage (Injury Stoppage) inside the same possession ID -> breaks STP!
        make_sb_event(
            index=3,
            period=1,
            timestamp="00:01:05.000",
            possession=1,
            possession_team_id=100,
            team_id=100,
            event_type="Injury Stoppage",
        ),
        make_sb_event(
            index=4,
            period=1,
            timestamp="00:01:20.000",
            possession=1,
            possession_team_id=100,
            team_id=100,
            event_type="Pass",
            location=[70.0, 40.0],
        ),
        # Possession 2 (possession change) -> first event must NOT subtract Possession 1 prob!
        make_sb_event(
            index=5,
            period=1,
            timestamp="00:01:25.000",
            possession=2,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=200,
            team_name="Team B",
            event_type="Ball Recovery",
            play_pattern="From Counter",
            location=[45.0, 35.0],
        ),
        make_sb_event(
            index=6,
            period=1,
            timestamp="00:01:27.000",
            possession=2,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=200,
            team_name="Team B",
            event_type="Pass",
            play_pattern="From Counter",
            location=[65.0, 35.0],
        ),
        # Period 2, Possession 2 (same possession ID, new period) -> must NOT bridge Period 1!
        make_sb_event(
            index=7,
            period=2,
            timestamp="00:00:05.000",
            possession=2,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=200,
            team_name="Team B",
            event_type="Carry",
            location=[55.0, 40.0],
        ),
    ]
    events_df = parse_match_events(raw, match_id=99)

    pred_rows = pd.DataFrame(
        [
            {
                "match_id": 99,
                "row_position": 0,
                "event_index": 1,
                "period": 1,
                "possession": 1,
                "possession_team_id": 100,
                "event_type": "Pass",
                "danger_10s": 0,
                "prob": 0.10,
            },
            {
                "match_id": 99,
                "row_position": 1,
                "event_index": 2,
                "period": 1,
                "possession": 1,
                "possession_team_id": 100,
                "event_type": "Carry",
                "danger_10s": 0,
                "prob": 0.25,
            },
            {
                "match_id": 99,
                "row_position": 3,
                "event_index": 4,
                "period": 1,
                "possession": 1,
                "possession_team_id": 100,
                "event_type": "Pass",
                "danger_10s": 0,
                "prob": 0.50,
            },
            {
                "match_id": 99,
                "row_position": 4,
                "event_index": 5,
                "period": 1,
                "possession": 2,
                "possession_team_id": 200,
                "event_type": "Ball Recovery",
                "danger_10s": 0,
                "prob": 0.05,
            },
            {
                "match_id": 99,
                "row_position": 5,
                "event_index": 6,
                "period": 1,
                "possession": 2,
                "possession_team_id": 200,
                "event_type": "Pass",
                "danger_10s": 1,
                "prob": 0.40,
            },
            {
                "match_id": 99,
                "row_position": 6,
                "event_index": 7,
                "period": 2,
                "possession": 2,
                "possession_team_id": 200,
                "event_type": "Carry",
                "danger_10s": 0,
                "prob": 0.12,
            },
        ]
    )

    stp_df = compute_sequential_threat_progression(
        predictions_df=pred_rows,
        prob_col="prob",
        events_by_match={99: events_df},
    )

    # Row 0 (idx=1): first event in possession 1 -> invalid
    assert not bool(stp_df.loc[0, "stp_valid"])
    assert np.isnan(stp_df.loc[0, "stp"])

    # Row 1 (idx=2): consecutive in possession 1 -> +0.15
    assert bool(stp_df.loc[1, "stp_valid"])
    np.testing.assert_allclose(stp_df.loc[1, "stp"], 0.15, atol=1e-9)

    # Row 2 (idx=4): after Injury Stoppage in possession 1 -> strictly isolated (invalid)
    assert not bool(stp_df.loc[2, "stp_valid"])
    assert np.isnan(stp_df.loc[2, "stp"])

    # Row 3 (idx=5): possession changed to 2 -> invalid
    assert not bool(stp_df.loc[3, "stp_valid"])
    assert np.isnan(stp_df.loc[3, "stp"])

    # Row 4 (idx=6): consecutive in possession 2 (From Counter -> Transition) -> +0.35
    assert bool(stp_df.loc[4, "stp_valid"])
    np.testing.assert_allclose(stp_df.loc[4, "stp"], 0.35, atol=1e-9)
    assert stp_df.loc[4, "stp_action_category"] == "Transition"

    # Row 5 (idx=7): period changed (period 1 -> 2, even with same possession=2) -> invalid
    assert not bool(stp_df.loc[5, "stp_valid"])
    assert np.isnan(stp_df.loc[5, "stp"])

    profiles = aggregate_stp_profiles(stp_df, prob_col="prob")
    assert profiles["overall"]["valid_same_possession_transitions"] == 2
    assert profiles["by_action_type"]["Carry"]["count"] == 1
    assert profiles["by_action_type"]["Transition"]["count"] == 1


def test_temporal_cnn_causal_mask_invariance() -> None:
    """Mutating any future position s > t must not alter TemporalCNN1D outputs at <= t."""
    torch = pytest.importorskip("torch")
    from tactical_lab.models_sequence import TemporalCNN1D, seed_everything

    seed_everything(42)
    batch_size, seq_len, c_dim = 4, 8, len(CONTINUOUS_STEP_FEATURES)

    cont_base = torch.randn(batch_size, seq_len, c_dim)
    cat_base = torch.stack(
        [
            torch.randint(1, CATEGORICAL_VOCAB_SIZES[0], (batch_size, seq_len)),
            torch.randint(1, CATEGORICAL_VOCAB_SIZES[1], (batch_size, seq_len)),
            torch.randint(1, CATEGORICAL_VOCAB_SIZES[2], (batch_size, seq_len)),
        ],
        dim=-1,
    )
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    mask[0, :3] = False  # Left-padded sequence
    cont_base[~mask] = 0.0
    cat_base[~mask] = PAD_TOKEN_ID

    model = TemporalCNN1D(
        continuous_dim=c_dim,
        out_dim=1,
        categorical_vocab_sizes=CATEGORICAL_VOCAB_SIZES,
        channels=32,
        kernel_size=3,
        dilations=(1, 2, 4),
        dropout=0.0,
    )

    for mode in ("eval", "train"):
        model.eval() if mode == "eval" else model.train()
        with torch.no_grad():
            out_base = model.forward_sequence(cont_base, cat_base, mask)

        for cutoff in (2, 4, 6):
            cont_mut = cont_base.clone()
            cat_mut = cat_base.clone()
            cont_mut[:, cutoff + 1 :, :] = 50.0
            cat_mut[:, cutoff + 1 :, :] = 1
            with torch.no_grad():
                out_mut = model.forward_sequence(cont_mut, cat_mut, mask)

            torch.testing.assert_close(
                out_base[:, : cutoff + 1, :],
                out_mut[:, : cutoff + 1, :],
                atol=1e-6,
                rtol=1e-6,
            )


def test_small_causal_transformer_causal_invariance_and_left_padding_grads() -> None:
    """Verify strict causal mask invariance, zero NaN gradients on left padding, and attention."""
    torch = pytest.importorskip("torch")
    from tactical_lab.models_sequence import (
        SmallCausalTransformer,
        TransformerForwardOutput,
        seed_everything,
    )

    seed_everything(42)
    batch_size, seq_len, c_dim = 4, 8, len(CONTINUOUS_STEP_FEATURES)

    cont_base = torch.randn(batch_size, seq_len, c_dim)
    cat_base = torch.stack(
        [
            torch.randint(1, CATEGORICAL_VOCAB_SIZES[0], (batch_size, seq_len)),
            torch.randint(1, CATEGORICAL_VOCAB_SIZES[1], (batch_size, seq_len)),
            torch.randint(1, CATEGORICAL_VOCAB_SIZES[2], (batch_size, seq_len)),
        ],
        dim=-1,
    )
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    mask[0, :7] = False  # Length-1 sequence (7 left-padded tokens)
    mask[1, :4] = False  # Length-4 sequence
    cont_base[~mask] = 0.0
    cat_base[~mask] = PAD_TOKEN_ID

    model = SmallCausalTransformer(
        continuous_dim=c_dim,
        out_dim=1,
        categorical_vocab_sizes=CATEGORICAL_VOCAB_SIZES,
        d_model=64,
        nhead=4,
        dim_feedforward=128,
        num_layers=2,
        dropout=0.0,
    )
    model.eval()

    with torch.no_grad():
        out_base = model.forward_sequence(cont_base, cat_base, mask)

    for cutoff in (2, 4, 6):
        cont_mut = cont_base.clone()
        cat_mut = cat_base.clone()
        cont_mut[:, cutoff + 1 :, :] = -42.0
        cat_mut[:, cutoff + 1 :, :] = 1
        with torch.no_grad():
            out_mut = model.forward_sequence(cont_mut, cat_mut, mask)

        torch.testing.assert_close(
            out_base[:, : cutoff + 1, :],
            out_mut[:, : cutoff + 1, :],
            atol=1e-6,
            rtol=1e-6,
        )

    # Verify return_attention=True outputs descriptive attention explicitly tagged non-causal.
    with torch.no_grad():
        attn_out = model(cont_base, cat_base, mask, return_attention=True)
    assert isinstance(attn_out, TransformerForwardOutput)
    assert attn_out.is_causal_explanation is False
    assert "descriptive" in attn_out.attention_disclaimer.lower()
    assert attn_out.last_step_descriptive_attention.shape == (batch_size, seq_len)
    assert torch.all(torch.isfinite(attn_out.last_step_descriptive_attention))
    # Padded positions must receive strictly 0 attention weight from e_t.
    assert torch.all(attn_out.last_step_descriptive_attention[~mask] == 0.0)
    torch.testing.assert_close(
        attn_out.last_step_descriptive_attention.sum(dim=-1),
        torch.ones(batch_size),
        atol=1e-5,
        rtol=1e-5,
    )

    # Verify backprop produces finite gradients (no NaNs from left-padded queries).
    model.train()
    logits = model(cont_base, cat_base, mask)
    loss = logits.pow(2).mean()
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient in {name}"


def test_occlusion_attribution_shape_and_finite_values() -> None:
    """Verify event-level occlusion returns shape (N, k), finite values, and 0 on padded slots."""
    pytest.importorskip("torch")
    from tactical_lab.models_sequence import SmallCausalTransformer, seed_everything

    seed_everything(123)
    n_samples, seq_len, c_dim = 6, 8, len(CONTINUOUS_STEP_FEATURES)
    rng = np.random.default_rng(123)

    cont = rng.normal(size=(n_samples, seq_len, c_dim)).astype(np.float32)
    cat = np.stack(
        [
            rng.integers(1, CATEGORICAL_VOCAB_SIZES[0], size=(n_samples, seq_len)),
            rng.integers(1, CATEGORICAL_VOCAB_SIZES[1], size=(n_samples, seq_len)),
            rng.integers(1, CATEGORICAL_VOCAB_SIZES[2], size=(n_samples, seq_len)),
        ],
        axis=-1,
    ).astype(np.int64)
    mask = np.zeros((n_samples, seq_len), dtype=np.bool_)
    for i in range(n_samples):
        vlen = min(seq_len, i + 1)
        mask[i, seq_len - vlen :] = True
    cont[~mask] = 0.0
    cat[~mask] = PAD_TOKEN_ID

    model = SmallCausalTransformer(
        continuous_dim=c_dim,
        out_dim=1,
        categorical_vocab_sizes=CATEGORICAL_VOCAB_SIZES,
        d_model=32,
        nhead=4,
        dim_feedforward=64,
        num_layers=2,
        dropout=0.0,
    )

    occ = compute_transformer_occlusion(
        model=model,
        continuous_scaled=cont,
        categorical=cat,
        mask=mask,
        batch_size=4,
        use_amp=False,
        device="cpu",
    )

    assert occ.base_probs.shape == (n_samples,)
    assert occ.occlusion_delta_p.shape == (n_samples, seq_len)
    assert occ.descriptive_attention.shape == (n_samples, seq_len)
    assert np.all(np.isfinite(occ.base_probs))
    assert np.all(np.isfinite(occ.occlusion_delta_p))
    assert np.all(np.isfinite(occ.descriptive_attention))
    assert np.all(occ.occlusion_delta_p[~mask] == 0.0)
    assert np.all(occ.descriptive_attention[~mask] == 0.0)
    assert occ.attention_is_causal_explanation is False


def test_phase2_pipeline_end_to_end_smoke(tmp_path: Path) -> None:
    """Mini end-to-end smoke test verifying all Phase 2 JSON artifacts and manifest fields."""
    pytest.importorskip("torch")
    from tactical_lab.phase2 import run_phase2_pipeline

    match_rows = []
    events_by_match: dict[int, pd.DataFrame] = {}
    pairs = [
        ("Morocco", "Spain", 101, 102),
        ("Argentina", "France", 103, 104),
        ("France", "England", 104, 105),
        ("Brazil", "Croatia", 106, 107),
        ("Germany", "Japan", 108, 109),
        ("Morocco", "Portugal", 101, 110),
        ("Argentina", "Netherlands", 103, 111),
        ("Spain", "Germany", 102, 108),
        ("England", "Senegal", 105, 112),
        ("Portugal", "Switzerland", 110, 113),
    ]
    for mid, (home, away, hid, aid) in enumerate(pairs, start=1):
        match_rows.append(
            {
                "match_id": mid,
                "competition_id": 43,
                "season_id": 106,
                "match_date": "2022-12-06",
                "kick_off": "16:00:00.000",
                "home_team_id": hid,
                "home_team_name": home,
                "away_team_id": aid,
                "away_team_name": away,
                "home_score": 1,
                "away_score": 0,
                "stage_name": "Knockout",
            }
        )
        events_by_match[mid] = _build_fixture_match(
            match_id=mid,
            home_team=home,
            away_team=away,
            home_id=hid,
            away_id=aid,
        )

    matches_df = pd.DataFrame(match_rows)
    config = Phase2Config(
        raw_data_dir=tmp_path / "raw",
        artifacts_dir=tmp_path / "phase2_artifacts",
        n_splits=5,
        internal_val_fraction=0.25,
        split_seed=42,
        seeds=[42, 43],
        bootstrap_resamples=20,
        batch_size=32,
        max_epochs=2,
        early_stopping_patience=2,
        d_model=16,
        nhead=2,
        dim_feedforward=32,
        cnn_channels=16,
        use_amp=False,
        xgb_n_estimators=10,
        xgb_n_jobs=1,
        curated_replay_count=5,
        occlusion_max_sequences=20,
    )

    out = run_phase2_pipeline(
        config=config,
        device="cpu",
        verbose=False,
        matches_df_override=matches_df,
        events_by_match_override=events_by_match,
    )

    art = config.artifacts_dir
    for fname in (
        "phase2_summary.json",
        "phase2_summary.md",
        "ablations_summary.json",
        "stp_team_profiles.json",
        "curated_replays.json",
        "phase2_manifest.json",
    ):
        assert (art / fname).exists(), f"Missing expected artifact: {fname}"

    assert set(out["ablations_summary"]["deltas_vs_full"].keys()) == set(ABLATION_NAMES)
    assert out["phase2_manifest"]["dataset"]["euro_2024_touched"] is False
    assert out["phase2_manifest"]["seeds"] == [42, 43]
    assert "torch_version" in out["phase2_manifest"]["hardware"]
    assert len(out["curated_replays"]) > 0

    # Verify curated replay includes OOF probabilities, STP, occlusion, and descriptive attention.
    first_replay = out["curated_replays"][0]
    elig_events = [e for e in first_replay["events"] if e["is_eligible_danger_event"]]
    assert len(elig_events) >= 3
    assert elig_events[0]["occlusion_attributions"] is not None
    assert elig_events[0]["descriptive_attention_weights"]["is_causal_explanation"] is False
