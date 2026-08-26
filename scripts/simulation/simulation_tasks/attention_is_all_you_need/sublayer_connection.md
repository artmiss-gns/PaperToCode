# Task: sublayer_connection

## Purpose

Wraps any Transformer sublayer (self-attention, cross-attention, or feed-forward) with a residual connection, dropout on the sublayer output, and post-norm layer normalization. Used around every sublayer in both encoder and decoder layers.

## Interface

```python
class SublayerConnection(nn.Module):
    def __init__(self, d_model: int = 512, dropout: float = 0.1):
        ...

    def forward(self, x: torch.Tensor, sublayer: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        ...
```

Parameters:
- `d_model`: size of the last dimension of `x`; LayerNorm normalizes over this dimension. Default `512`.
- `dropout`: dropout probability applied to the sublayer output before residual addition. Default `0.1`.

`forward` arguments:
- `x`: `float32` tensor of shape `(batch, seq_len, d_model)` — the residual source / sublayer input.
- `sublayer`: a callable (e.g., a bound method or `nn.Module`) accepting a single `float32` tensor of shape `(batch, seq_len, d_model)` and returning a `float32` tensor of the same shape. It may carry its own parameters but does not receive any parameters from this module.

Return:
- `output`: `float32` tensor of shape `(batch, seq_len, d_model)` — `LayerNorm(x + Dropout(Sublayer(x)))`.

## Algorithm

1. In `__init__`, construct `self.norm = nn.LayerNorm(d_model, eps=1e-6)`. This creates learnable `gamma` (weight, initialized to ones) and `beta` (bias, initialized to zeros) of shape `(d_model,)`, and normalizes over the last dimension using the standard formulation $\gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + 10^{-6}}} + \beta$ where $\mu, \sigma^2$ are computed over the last dimension.
2. In `__init__`, construct `self.dropout = nn.Dropout(dropout)`.
3. In `forward`, compute `sublayer_out = sublayer(x)`.
4. Compute `dropped = self.dropout(sublayer_out)`.
5. Compute `residual = x + dropped`.
6. Compute `output = self.norm(residual)`.
7. Return `output`.

## Numerical Behavior

All computation is `float32`. The LayerNorm step is precision-sensitive: it computes variance over the last dimension and divides by $\sqrt{\sigma^2 + 10^{-6}}$. The epsilon $10^{-6}$ is smaller than PyTorch's default ($10^{-5}$), so near-zero-variance input dimensions are less protected against division blow-up; this matches the paper's stated value. Dropout in training mode scales active elements by $1/(1-p)$ and zeros others, which does not change expected value but does change variance fed into LayerNorm. In eval mode, dropout is identity.

## Edge Cases & Failure Mode Analysis

- `sublayer` returns a tensor of a different shape than `(batch, seq_len, d_model)`: the residual addition `x + dropped` will either broadcast (silently wrong) or raise depending on the mismatch. The module does not validate shape; callers must guarantee matching shapes.
- `seq_len = 0`: LayerNorm over a zero-length last dimension is impossible since the last dimension is `d_model` (always 512), so this is not an issue; a zero-length sequence dimension is fine and produces a zero-length output batch.
- Batch size 1 or sequence length 1: LayerNorm computes mean/variance over the `d_model` dimension only, so single-element batches or single-token sequences are handled normally.
- Eval mode: dropout must be disabled (standard `nn.Module.eval()` behavior). The Required Check holds only when `self.training == False`.

Most dangerous failure mode: Applying dropout to `x` instead of `sublayer_out`, or applying LayerNorm before the residual addition (pre-norm). Both produce output of the correct shape and plausible values, so they pass a shape check and may even pass a loose value check. A test must verify the exact eval-mode formula `LayerNorm(x + Sublayer(x))` with an independent recomputation, and must verify that in training mode the output changes when dropout is active (confirming dropout is applied to the sublayer output, not skipped or applied to the wrong tensor).

## Acceptance Criteria

- Construct `SublayerConnection(d_model=512, dropout=0.1)`, call `.eval()`, pass `x` of shape `(2, 10, 512)` with known float32 values and a `sublayer` that is a simple function (e.g., `lambda t: t * 2`). Independently compute `expected = LayerNorm_manual(x + 2*x)` using the LayerNorm formula with `eps=1e-6`, `gamma=1`, `beta=0` over the last dimension. Assert output equals `expected` within `1e-5` absolute tolerance.
- With the same setup, assert output shape equals input shape `(2, 10, 512)` and dtype is `float32`.
- Call `.train()`, set manual seed, run the same forward, and assert output differs from the eval-mode output (dropout is active). Then run forward twice with the same seed and assert outputs are identical (reproducibility).
- Construct with `d_model=64`, call `.eval()`, pass `x` of shape `(1, 5, 64)` and `sublayer = lambda t: t`. Independently compute expected LayerNorm of `2*x` with `eps=1e-6` over the last dimension. Assert match within `1e-5`.
- Assert `self.norm.weight` has shape `(d_model,)` initialized to ones and `self.norm.bias` has shape `(d_model,)` initialized to zeros immediately after construction.

## Out of Scope

- Does not implement the sublayer itself (attention or FFN); the callable is provided by the caller.
- Does not implement positional encoding dropout or embedding dropout; this dropout applies only to the sublayer output.
- Does not handle attention mask creation or propagation; masks are consumed inside the `sublayer` callable.

## Open Questions

None.