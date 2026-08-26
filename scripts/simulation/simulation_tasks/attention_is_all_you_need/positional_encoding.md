# Task: positional_encoding

## Purpose

Injects positional information into token embeddings by adding fixed sine/cosine positional encodings. Sits inside `transformer_model`, applied to the embedding lookup output (after scaling by $\sqrt{d_{\text{model}}}$) before dropout.

## Interface

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 512, max_seq_len: int = 5000, dropout: float = 0.1):
        ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: float32, shape (batch, seq_len, d_model)
        returns: float32, shape (batch, seq_len, d_model)
        """
```

`d_model` is the embedding dimension; must match the last dimension of `x`. `max_seq_len` is the maximum position index pre-computed in the buffer; `seq_len` of the input must not exceed `max_seq_len`. `dropout` here is applied by this module to its output (consistent with the shared convention that dropout is applied to the sum of embedding + positional encoding inside `transformer_model`). If the caller (`transformer_model`) applies that dropout itself instead, the `dropout` argument may be set to `0.0`; the buffer and addition behavior are unaffected.

Semantics of output: `output = dropout(x + PE[:seq_len])`, where `PE` is the pre-computed `(max_seq_len, d_model)` buffer broadcast over the batch dimension. When `dropout=0.0` (or in eval mode), `output = x + PE[:seq_len]` exactly.

## Algorithm

1. In `__init__`, compute the positional encoding buffer `pe` of shape `(max_seq_len, d_model)`, dtype `float32`:
   - Create `position = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)`, shape `(max_seq_len, 1)`.
   - Create `div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))`, shape `(d_model // 2,)`. This equals $10000^{-2i/d_{\text{model}}}$ for $i = 0 \dots d_{\text{model}}/2 - 1$.
   - Set `pe[:, 0::2] = torch.sin(position * div_term)` — even indices.
   - Set `pe[:, 1::2] = torch.cos(position * div_term)` — odd indices.
   - Store as a non-persistent buffer: `self.register_buffer('pe', pe, persistent=False)`.
   - `self.dropout = nn.Dropout(dropout)`.

2. In `forward(self, x)`:
   - `x` has shape `(batch, seq_len, d_model)`.
   - Add positional encoding: `x = x + self.pe[:x.size(1), :].unsqueeze(0)` — slice the buffer to `seq_len`, then broadcast over batch.
   - Apply dropout: `return self.dropout(x)`.

Shape-tracking table:

| Operation | Input shape(s) | Output shape |
|---|---|---|
| `position` creation | — | `(max_seq_len, 1)` |
| `div_term` creation | — | `(d_model // 2,)` |
| `pe[:, 0::2] = sin(position * div_term)` | `(max_seq_len, 1)` × `(d_model//2,)` broadcast | `(max_seq_len, d_model//2)` |
| `pe[:, 1::2] = cos(position * div_term)` | `(max_seq_len, 1)` × `(d_model//2,)` broadcast | `(max_seq_len, d_model//2)` |
| `self.pe[:seq_len, :].unsqueeze(0)` | `(max_seq_len, d_model)` | `(1, seq_len, d_model)` |
| `x + pe_slice` | `(batch, seq_len, d_model)` + `(1, seq_len, d_model)` | `(batch, seq_len, d_model)` |
| `self.dropout(x)` | `(batch, seq_len, d_model)` | `(batch, seq_len, d_model)` |

## Numerical Behavior

All computation in `float32`. The `div_term` computation uses the numerically stable form `exp(2i * (-log(10000)/d_model))` rather than computing `10000 ** (2i/d_model)` directly, avoiding large intermediate powers. `sin` and `cos` are standard `torch` elementwise ops; no precision sensitivity beyond standard float32 behavior. No large-negative masking, no divisions by small numbers, no exponentials of large positive values in this task.

## Edge Cases & Failure Mode Analysis

- `seq_len == 0`: slicing `self.pe[:0, :]` yields an empty `(1, 0, d_model)` tensor; addition preserves the empty shape. No crash required; output is `(batch, 0, d_model)`.
- `seq_len > max_seq_len`: slicing yields only `max_seq_len` rows; the broadcast addition would fail with a shape mismatch. No silent truncation; the error is acceptable.
- `d_model` odd: `pe[:, 1::2]` would have one fewer column than `pe[:, 0::2]`. The `d_model=512` convention is even, so this is not exercised, but the slicing pattern requires an even `d_model`.
- Position 0: even indices add `sin(0)=0`, odd indices add `cos(0)=1`. This is the key correctness anchor.
- Buffer must not be a learnable parameter: `register_buffer(..., persistent=False)` ensures it is moved with `.to(device)` but not saved in `state_dict` and never receives gradients.

Most dangerous failure mode: computing `div_term` with `2i` as an integer that does not actually range over `0, 2, 4, ..., d_model-2` but instead a misaligned stride, causing the sine/cosine frequencies to be off by one index. The output shape would be correct and values would look plausible, but the encoding would not match the paper's formula. A test must verify the exact added value at a known position (e.g., position 1, indices 0 and 1) against an independent recomputation of the formula, not just check shape or that position 0 adds `0`/`1` (which holds for any frequency assignment).

## Acceptance Criteria

- Construct `PositionalEncoding(d_model=512, max_seq_len=5000, dropout=0.0)`; call in eval mode (or with `dropout=0.0`) on `x = torch.zeros(1, 10, 512)`. The output equals `self.pe[:10, :]` exactly (tolerance 0, since adding zero and `dropout=0`). Verify index `(0, 0, 0)` == 0 (sin(0)) and `(0, 0, 1)` == 1 (cos(0)).
- For `x = torch.zeros(1, 10, 512)` with `dropout=0.0`, verify output at position `pos=1`, index `2i=0` equals `sin(1 / 10000^(0/512)) = sin(1.0)`, and at index `2i+1=1` equals `cos(1.0)`. Verify at `pos=1`, index `2` equals `sin(1 / 10000^(2/512))` and index `3` equals `cos(1 / 10000^(2/512))`. Recompute expected values independently with `math.sin`/`math.cos` and `10000 ** (2i/512)`, compare with tolerance `1e-5`.
- For a non-zero `x` (e.g., `torch.randn(2, 5, 512)`), with `dropout=0.0`, verify `output == x + pe[:5, :]` elementwise (tolerance `1e-6`).
- Verify `pe` is registered as a buffer, not a parameter: `list(module.parameters())` is empty (no learnable params), and `module.pe` exists as a tensor attribute.
- Verify the buffer is non-persistent: `module.state_dict()` does not contain a `pe` key.
- Verify output dtype is `float32` when input is `float32`.
- Verify device movement: after `module.to('cpu')` (or another available device), `module.pe.device` matches `x.device`, and `forward` runs without device mismatch. (Tester should run on the default device available.)

## Out of Scope

- Embedding lookup and the $\sqrt{d_{\text{model}}}$ scaling of embeddings — handled by `token_embedding` / `transformer_model`.
- The dropout applied to embedding+PE inside `transformer_model` is owned here only when this module's `dropout` is non-zero; the caller decides whether to use this module's dropout or apply its own. This module does not assume which.
- Source/target padding masks — not relevant to positional encoding.
- Any learnable parameters — this module has none.

## Open Questions

None.