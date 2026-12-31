"""PyTorch causal sequential models (TemporalCNN1D and SmallCausalTransformer) and training loop."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - triggered only without [deep]
    raise ImportError(
        "PyTorch is required for tactical_lab.models_sequence. "
        "Install optional deep dependencies with: pip install -e '.[deep]'"
    ) from exc

from tactical_lab.sequence_data import CATEGORICAL_VOCAB_SIZES, PAD_TOKEN_ID

DEFAULT_CATEGORICAL_EMB_DIMS: tuple[int, int, int] = (12, 8, 4)
DESCRIPTIVE_ATTENTION_DISCLAIMER: str = (
    "Supplementary descriptive attention weights only; not a causal explanation."
)


def seed_everything(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve execution device, preferring CUDA when available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def format_device_label(device: str | torch.device | None = None) -> str:
    """Return a concise human-readable label for the active PyTorch execution device."""
    dev = resolve_device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        return f"cuda:{idx} ({torch.cuda.get_device_name(idx)})"
    return str(dev)


def get_runtime_hardware_info() -> dict[str, Any]:
    """Return PyTorch, CUDA, and GPU device metadata for reproducible manifests."""
    cuda_available = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "cpu_only"
    return {
        "torch_version": str(torch.__version__),
        "cuda_available": cuda_available,
        "cuda_version": str(torch.version.cuda) if torch.version.cuda is not None else None,
        "cudnn_version": (
            int(torch.backends.cudnn.version())
            if cuda_available and torch.backends.cudnn.is_available()
            else None
        ),
        "gpu_count": int(torch.cuda.device_count()) if cuda_available else 0,
        "gpu_model": gpu_name,
    }


def _last_valid_indices(mask: torch.Tensor) -> torch.Tensor:
    """Return the index of the last valid (True) step per sequence in shape (B,)."""
    batch_size, seq_len = mask.shape
    positions = torch.arange(seq_len, device=mask.device).unsqueeze(0).expand(batch_size, seq_len)
    masked_pos = torch.where(mask, positions, torch.full_like(positions, -1))
    return masked_pos.max(dim=1).values.clamp(min=0)


class _CategoricalAndContinuousInput(nn.Module):
    """Shared input encoder combining continuous step features with learned token embeddings."""

    def __init__(
        self,
        continuous_dim: int,
        categorical_vocab_sizes: tuple[int, ...] = CATEGORICAL_VOCAB_SIZES,
        categorical_emb_dims: tuple[int, ...] = DEFAULT_CATEGORICAL_EMB_DIMS,
        out_dim: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if len(categorical_vocab_sizes) != len(categorical_emb_dims):
            raise ValueError(
                "categorical_vocab_sizes and categorical_emb_dims must have equal length."
            )
        self.continuous_dim = int(continuous_dim)
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(num_embeddings=vsize, embedding_dim=edim, padding_idx=PAD_TOKEN_ID)
                for vsize, edim in zip(categorical_vocab_sizes, categorical_emb_dims, strict=True)
            ]
        )
        in_total = self.continuous_dim + sum(categorical_emb_dims)
        self.proj = nn.Linear(in_total, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        continuous: torch.Tensor,
        categorical: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        emb_parts = [emb(categorical[:, :, i]) for i, emb in enumerate(self.embeddings)]
        if self.continuous_dim > 0:
            x = torch.cat([continuous, *emb_parts], dim=-1)
        else:
            x = torch.cat(emb_parts, dim=-1)
        h = self.dropout(self.norm(self.proj(x)))
        return h * mask.unsqueeze(-1).to(h.dtype)


class ResidualDilatedCausalBlock(nn.Module):
    """Residual dilated causal 1D convolutional block with strict left-only padding.

    Uses per-timestep LayerNorm instead of BatchNorm so statistics never mix across
    timesteps and causal invariance holds in both train() and eval() modes.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )
        self.norm1 = nn.LayerNorm(channels)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )
        self.norm2 = nn.LayerNorm(channels)
        self.drop2 = nn.Dropout(dropout)

    def _causal_conv(self, conv: nn.Conv1d, x_btc: torch.Tensor) -> torch.Tensor:
        # x_btc: (B, T, C) -> (B, C, T), pad strictly on the left, conv, back to (B, T, C).
        x_bct = x_btc.transpose(1, 2)
        if self.left_pad > 0:
            x_bct = F.pad(x_bct, (self.left_pad, 0))
        out_bct = conv(x_bct)
        return out_bct.transpose(1, 2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).to(x.dtype)
        h = self._causal_conv(self.conv1, x)
        h = self.drop1(F.gelu(self.norm1(h))) * mask_f
        h = self._causal_conv(self.conv2, h)
        h = self.drop2(F.gelu(self.norm2(h))) * mask_f
        return (x + h) * mask_f


class TemporalCNN1D(nn.Module):
    """Causal 1D Temporal CNN with categorical embeddings and 3 residual dilated blocks."""

    def __init__(
        self,
        continuous_dim: int,
        out_dim: int = 1,
        categorical_vocab_sizes: tuple[int, ...] = CATEGORICAL_VOCAB_SIZES,
        categorical_emb_dims: tuple[int, ...] = DEFAULT_CATEGORICAL_EMB_DIMS,
        channels: int = 64,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.input_encoder = _CategoricalAndContinuousInput(
            continuous_dim=continuous_dim,
            categorical_vocab_sizes=categorical_vocab_sizes,
            categorical_emb_dims=categorical_emb_dims,
            out_dim=channels,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [
                ResidualDilatedCausalBlock(
                    channels=channels,
                    kernel_size=kernel_size,
                    dilation=d,
                    dropout=dropout,
                )
                for d in dilations
            ]
        )
        self.final_norm = nn.LayerNorm(channels)
        self.head = nn.Linear(channels, out_dim)

    def forward_sequence(
        self,
        continuous: torch.Tensor,
        categorical: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute causal per-step logits of shape (B, T, out_dim)."""
        h = self.input_encoder(continuous, categorical, mask)
        for block in self.blocks:
            h = block(h, mask)
        h = self.final_norm(h)
        return self.head(h)

    def forward(
        self,
        continuous: torch.Tensor,
        categorical: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked last-step logits of shape (B, out_dim)."""
        seq_logits = self.forward_sequence(continuous, categorical, mask)
        last_idx = _last_valid_indices(mask)
        batch_idx = torch.arange(seq_logits.size(0), device=seq_logits.device)
        return seq_logits[batch_idx, last_idx, :]


@dataclass
class TransformerForwardOutput:
    """Output bundle from SmallCausalTransformer when return_attention=True."""

    logits: torch.Tensor
    descriptive_attention_weights: torch.Tensor  # shape (B, T, T)
    last_step_descriptive_attention: torch.Tensor  # shape (B, T)
    attention_disclaimer: str = DESCRIPTIVE_ATTENTION_DISCLAIMER
    is_causal_explanation: bool = False


class PreLNCausalTransformerLayer(nn.Module):
    """Single Pre-LN Transformer encoder layer with explicit causal + padding attention mask."""

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        dim_feedforward: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.nhead = int(nhead)
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask_3d: torch.Tensor,
        valid_mask: torch.Tensor,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        normed = self.norm1(x)
        attn_out, attn_weights = self.self_attn(
            normed,
            normed,
            normed,
            attn_mask=attn_mask_3d,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        x = (x + self.drop1(attn_out)) * mask_f
        x = (x + self.ffn(self.norm2(x))) * mask_f
        return x, attn_weights


class SmallCausalTransformer(nn.Module):
    """2-layer Pre-LN Causal Transformer with learned embeddings and masked last-step readout."""

    def __init__(
        self,
        continuous_dim: int,
        out_dim: int = 1,
        categorical_vocab_sizes: tuple[int, ...] = CATEGORICAL_VOCAB_SIZES,
        categorical_emb_dims: tuple[int, ...] = DEFAULT_CATEGORICAL_EMB_DIMS,
        d_model: int = 64,
        nhead: int = 4,
        dim_feedforward: int = 128,
        num_layers: int = 2,
        dropout: float = 0.15,
        max_seq_len: int = 32,
    ) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.max_seq_len = int(max_seq_len)

        self.input_encoder = _CategoricalAndContinuousInput(
            continuous_dim=continuous_dim,
            categorical_vocab_sizes=categorical_vocab_sizes,
            categorical_emb_dims=categorical_emb_dims,
            out_dim=d_model,
            dropout=dropout,
        )
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.pos_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [
                PreLNCausalTransformerLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def _build_causal_attn_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """Build a 3D boolean mask (B * nhead, T, T) where True blocks attention.

        For valid query i (mask[b, i] == True), key j is allowed iff j <= i and mask[b, j].
        For padded query i (mask[b, i] == False), self-attention on j == i is allowed so
        softmax never receives an all-masked row (preventing NaNs in forward/backward), while
        padded query outputs are explicitly zeroed after every layer.
        """
        batch_size, seq_len = mask.shape
        device = mask.device

        # Lower triangular causal matrix: True where j <= i.
        causal_allowed = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        # key_valid[b, i, j] = mask[b, j]
        key_valid = mask.unsqueeze(1).expand(batch_size, seq_len, seq_len)
        allowed = causal_allowed.unsqueeze(0) & key_valid

        # Prevent all-False rows on padded queries by enabling self-diagonal when ~mask[b, i].
        diag = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
        padded_query = (~mask).unsqueeze(2).expand(batch_size, seq_len, seq_len)
        allowed = allowed | (padded_query & diag)

        # PyTorch MultiheadAttention boolean attn_mask uses True = masked out (do not attend).
        blocked = ~allowed
        return blocked.repeat_interleave(self.nhead, dim=0)

    def _encode_sequence(
        self,
        continuous: torch.Tensor,
        categorical: torch.Tensor,
        mask: torch.Tensor,
        return_last_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        seq_len = mask.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}."
            )

        h = self.input_encoder(continuous, categorical, mask)
        pos_ids = torch.arange(seq_len, device=mask.device).unsqueeze(0)
        h = self.pos_dropout(h + self.pos_embedding(pos_ids)) * mask.unsqueeze(-1).to(h.dtype)

        attn_mask_3d = self._build_causal_attn_mask(mask)
        last_attn: torch.Tensor | None = None
        last_layer_idx = len(self.layers) - 1
        for idx, layer in enumerate(self.layers):
            need_w = return_last_attention and (idx == last_layer_idx)
            h, attn_w = layer(h, attn_mask_3d=attn_mask_3d, valid_mask=mask, need_weights=need_w)
            if need_w:
                last_attn = attn_w

        h = self.final_norm(h)
        return h, last_attn

    def forward_sequence(
        self,
        continuous: torch.Tensor,
        categorical: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute causal per-step logits of shape (B, T, out_dim)."""
        h, _ = self._encode_sequence(continuous, categorical, mask, return_last_attention=False)
        return self.head(h)

    def forward(
        self,
        continuous: torch.Tensor,
        categorical: torch.Tensor,
        mask: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | TransformerForwardOutput:
        """Compute masked last-step logits, optionally returning descriptive attention weights."""
        h, last_attn = self._encode_sequence(
            continuous,
            categorical,
            mask,
            return_last_attention=return_attention,
        )
        last_idx = _last_valid_indices(mask)
        batch_idx = torch.arange(h.size(0), device=h.device)
        logits = self.head(h[batch_idx, last_idx, :])

        if not return_attention:
            return logits

        assert last_attn is not None
        last_step_attn = last_attn[batch_idx, last_idx, :]
        # Explicitly zero out padded key positions for clean descriptive visualization.
        last_step_attn = last_step_attn * mask.to(last_step_attn.dtype)
        return TransformerForwardOutput(
            logits=logits,
            descriptive_attention_weights=last_attn,
            last_step_descriptive_attention=last_step_attn,
            attention_disclaimer=DESCRIPTIVE_ATTENTION_DISCLAIMER,
            is_causal_explanation=False,
        )


def build_sequence_model(
    model_name: Literal["temporal_cnn_1d", "small_causal_transformer"],
    continuous_dim: int,
    out_dim: int,
    categorical_vocab_sizes: tuple[int, ...] = CATEGORICAL_VOCAB_SIZES,
    *,
    dropout: float = 0.15,
    d_model: int = 64,
    nhead: int = 4,
    dim_feedforward: int = 128,
    num_transformer_layers: int = 2,
    cnn_channels: int = 64,
    cnn_kernel_size: int = 3,
    cnn_dilations: tuple[int, ...] = (1, 2, 4),
) -> nn.Module:
    """Instantiate TemporalCNN1D or SmallCausalTransformer with standardized hyperparameters."""
    if model_name == "temporal_cnn_1d":
        return TemporalCNN1D(
            continuous_dim=continuous_dim,
            out_dim=out_dim,
            categorical_vocab_sizes=categorical_vocab_sizes,
            channels=cnn_channels,
            kernel_size=cnn_kernel_size,
            dilations=cnn_dilations,
            dropout=dropout,
        )
    if model_name == "small_causal_transformer":
        return SmallCausalTransformer(
            continuous_dim=continuous_dim,
            out_dim=out_dim,
            categorical_vocab_sizes=categorical_vocab_sizes,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            num_layers=num_transformer_layers,
            dropout=dropout,
        )
    raise ValueError(
        f"Unknown sequence model: {model_name!r}. "
        "Expected 'temporal_cnn_1d' or 'small_causal_transformer'."
    )


@dataclass
class SequenceTrainResult:
    """Trained model weights (CPU) and epoch-level validation history for one fold/seed."""

    model: nn.Module
    best_epoch: int
    best_val_loss: float
    epochs_ran: int
    history: list[dict[str, float]]


def _to_device_tensors(
    continuous: np.ndarray,
    categorical: np.ndarray,
    mask: np.ndarray,
    targets: np.ndarray | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    cont_t = torch.from_numpy(np.ascontiguousarray(continuous, dtype=np.float32)).to(device)
    cat_t = torch.from_numpy(np.ascontiguousarray(categorical, dtype=np.int64)).to(device)
    mask_t = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.bool_)).to(device)
    y_t = (
        torch.from_numpy(np.ascontiguousarray(targets, dtype=np.int64)).to(device)
        if targets is not None
        else None
    )
    return cont_t, cat_t, mask_t, y_t


def train_sequence_model(
    model: nn.Module,
    *,
    x_cont_fit: np.ndarray,
    x_cat_fit: np.ndarray,
    mask_fit: np.ndarray,
    y_fit: np.ndarray,
    x_cont_val: np.ndarray,
    x_cat_val: np.ndarray,
    mask_val: np.ndarray,
    y_val: np.ndarray,
    task: Literal["danger_10s", "next_action"],
    seed: int = 42,
    batch_size: int = 1024,
    max_epochs: int = 25,
    early_stopping_patience: int = 5,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-2,
    use_amp: bool = True,
    num_workers: int = 0,
    device: str | torch.device | None = None,
) -> SequenceTrainResult:
    """Train a sequence model with AdamW, cosine LR decay, CUDA AMP, and validation early stop.

    When CUDA is available, pre-loads the entire fold's fit and validation sequence tensors
    directly into GPU VRAM once and iterates over shuffled GPU index slices (no CPU DataLoader
    per-batch transfers and no per-batch host-device synchronization stalls). Early stopping
    monitors strictly internal validation loss and never inspects held-out test matches.
    """
    _ = num_workers  # Retained in signature for config compatibility.
    seed_everything(seed)
    dev = resolve_device(device)
    is_cuda = dev.type == "cuda"
    amp_enabled = bool(use_amp and is_cuda)

    model = model.to(dev)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, max_epochs),
        eta_min=learning_rate * 0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    criterion: nn.Module = (
        nn.BCEWithLogitsLoss() if task == "danger_10s" else nn.CrossEntropyLoss()
    )

    # Pre-load fold tensors once onto the active device (VRAM when CUDA is available).
    cont_fit_t, cat_fit_t, mask_fit_t, y_fit_t = _to_device_tensors(
        x_cont_fit, x_cat_fit, mask_fit, y_fit, dev
    )
    cont_val_t, cat_val_t, mask_val_t, y_val_t = _to_device_tensors(
        x_cont_val, x_cat_val, mask_val, y_val, dev
    )
    assert y_fit_t is not None and y_val_t is not None

    y_fit_loss = y_fit_t.float() if task == "danger_10s" else y_fit_t.long()
    y_val_loss = y_val_t.float() if task == "danger_10s" else y_val_t.long()

    n_fit = int(y_fit_t.size(0))
    n_val = int(y_val_t.size(0))
    eval_batch_size = max(batch_size, 2048 if is_cuda else 1024)
    perm_gen = torch.Generator(device=dev).manual_seed(seed)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = torch.zeros((), dtype=torch.float64, device=dev)
        perm = torch.randperm(n_fit, generator=perm_gen, device=dev)

        for start in range(0, n_fit, batch_size):
            idx = perm[start : start + batch_size]
            b_cont = cont_fit_t[idx]
            b_cat = cat_fit_t[idx]
            b_mask = mask_fit_t[idx]
            b_y = y_fit_loss[idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                logits = model(b_cont, b_cat, b_mask)
                if task == "danger_10s":
                    loss = criterion(logits.squeeze(-1), b_y)
                else:
                    loss = criterion(logits, b_y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += loss.detach().to(torch.float64) * int(b_y.size(0))

        scheduler.step()

        # Evaluate strictly on internal validation matches.
        model.eval()
        val_loss_sum = torch.zeros((), dtype=torch.float64, device=dev)
        with torch.no_grad():
            for start in range(0, n_val, eval_batch_size):
                b_cont = cont_val_t[start : start + eval_batch_size]
                b_cat = cat_val_t[start : start + eval_batch_size]
                b_mask = mask_val_t[start : start + eval_batch_size]
                b_y = y_val_loss[start : start + eval_batch_size]

                with torch.amp.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=amp_enabled
                ):
                    logits = model(b_cont, b_cat, b_mask)
                    if task == "danger_10s":
                        loss = criterion(logits.squeeze(-1), b_y)
                    else:
                        loss = criterion(logits, b_y)

                val_loss_sum += loss.detach().to(torch.float64) * int(b_y.size(0))

        # Single device-to-host synchronization per epoch.
        train_loss = float(train_loss_sum.item()) / max(1, n_fit)
        val_loss = float(val_loss_sum.item()) / max(1, n_val)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stopping_patience:
                break

    model.load_state_dict(best_state)
    model = model.to("cpu")
    model.eval()

    # Release GPU tensor references promptly between folds and seeds.
    del cont_fit_t, cat_fit_t, mask_fit_t, y_fit_t, y_fit_loss
    del cont_val_t, cat_val_t, mask_val_t, y_val_t, y_val_loss
    del best_state

    return SequenceTrainResult(
        model=model,
        best_epoch=best_epoch,
        best_val_loss=float(best_val_loss),
        epochs_ran=len(history),
        history=history,
    )


@torch.no_grad()
def predict_sequence_model(
    model: nn.Module,
    *,
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    mask: np.ndarray,
    task: Literal["danger_10s", "next_action"],
    batch_size: int = 1024,
    use_amp: bool = True,
    device: str | torch.device | None = None,
    return_attention: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Run batched inference and return probabilities (and optional descriptive attention)."""
    n_samples = len(x_cont)
    if n_samples == 0:
        empty_p = (
            np.zeros(0, dtype=np.float64)
            if task == "danger_10s"
            else np.zeros((0, 4), dtype=np.float64)
        )
        if return_attention:
            return empty_p, np.zeros((0, mask.shape[1]), dtype=np.float32)
        return empty_p

    dev = resolve_device(device)
    is_cuda = dev.type == "cuda"
    amp_enabled = bool(use_amp and is_cuda)

    orig_device = next(model.parameters()).device
    model = model.to(dev)
    model.eval()

    cont_arr = np.ascontiguousarray(x_cont, dtype=np.float32)
    cat_arr = np.ascontiguousarray(x_cat, dtype=np.int64)
    mask_arr = np.ascontiguousarray(mask, dtype=np.bool_)

    prob_parts: list[np.ndarray] = []
    attn_parts: list[np.ndarray] = []

    if is_cuda:
        # Pre-load large contiguous chunks onto GPU VRAM once to avoid per-batch H2D/D2H stalls.
        vram_chunk_size = 131_072
        eval_batch_size = batch_size if return_attention else max(batch_size, 2048)
        for c_start in range(0, n_samples, vram_chunk_size):
            c_end = min(c_start + vram_chunk_size, n_samples)
            c_cont, c_cat, c_mask, _ = _to_device_tensors(
                cont_arr[c_start:c_end],
                cat_arr[c_start:c_end],
                mask_arr[c_start:c_end],
                None,
                dev,
            )
            chunk_probs: list[torch.Tensor] = []
            chunk_attn: list[torch.Tensor] = []
            chunk_len = c_end - c_start

            for start in range(0, chunk_len, eval_batch_size):
                b_cont = c_cont[start : start + eval_batch_size]
                b_cat = c_cat[start : start + eval_batch_size]
                b_mask = c_mask[start : start + eval_batch_size]

                with torch.amp.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=amp_enabled
                ):
                    if return_attention and isinstance(model, SmallCausalTransformer):
                        out = model(b_cont, b_cat, b_mask, return_attention=True)
                        assert isinstance(out, TransformerForwardOutput)
                        logits = out.logits
                        chunk_attn.append(out.last_step_descriptive_attention.float())
                    else:
                        logits = model(b_cont, b_cat, b_mask)

                logits_f32 = logits.float()
                if task == "danger_10s":
                    chunk_probs.append(torch.sigmoid(logits_f32.squeeze(-1)))
                else:
                    chunk_probs.append(torch.softmax(logits_f32, dim=-1))

            prob_parts.append(torch.cat(chunk_probs, dim=0).cpu().numpy().astype(np.float64))
            if chunk_attn:
                attn_parts.append(torch.cat(chunk_attn, dim=0).cpu().numpy())
            del c_cont, c_cat, c_mask, chunk_probs, chunk_attn
    else:
        for start in range(0, n_samples, batch_size):
            b_cont = torch.from_numpy(cont_arr[start : start + batch_size])
            b_cat = torch.from_numpy(cat_arr[start : start + batch_size])
            b_mask = torch.from_numpy(mask_arr[start : start + batch_size])

            if return_attention and isinstance(model, SmallCausalTransformer):
                out = model(b_cont, b_cat, b_mask, return_attention=True)
                assert isinstance(out, TransformerForwardOutput)
                logits = out.logits
                attn_parts.append(out.last_step_descriptive_attention.float().cpu().numpy())
            else:
                logits = model(b_cont, b_cat, b_mask)

            logits_f32 = logits.float()
            if task == "danger_10s":
                probs = torch.sigmoid(logits_f32.squeeze(-1)).cpu().numpy().astype(np.float64)
            else:
                probs = torch.softmax(logits_f32, dim=-1).cpu().numpy().astype(np.float64)
            prob_parts.append(probs)

    model.to(orig_device)

    all_probs = np.concatenate(prob_parts, axis=0)
    if return_attention:
        if not attn_parts:
            raise ValueError(
                "return_attention=True is only supported for SmallCausalTransformer."
            )
        return all_probs, np.concatenate(attn_parts, axis=0)
    return all_probs
