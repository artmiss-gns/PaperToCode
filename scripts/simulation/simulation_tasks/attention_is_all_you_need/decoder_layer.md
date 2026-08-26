# Task: decoder_layer

## Purpose

A single Transformer decoder layer composing three sublayers — masked self-attention, encoder-decoder cross-attention, and a position-wise feed-forward network — each wrapped in a residual connection with dropout and layer normalization. Stacked $N$ times inside the decoder stack.

## Interface

```python
class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        h: int = 8,
        d_k: int = 64,
        d_v: int = 64,
        d_ff: int = 2048,
        dropout: float = 0.1,
    ) -> None: ...

    def forward(
        self,
        x: torch.Tensor,                  # float32, (batch, tgt_len, d_model)
        encoder_output: torch.Tensor,     # float32, (batch, src_len, d_model)
        src_mask: Optional[torch.Tensor] = None,  # bool, broadcastable to (batch, n_heads, tgt_len, src_len); True = mask out
        tgt_mask: Optional[torch.Tensor] = None,  # bool, broadcastable to (batch, n_heads, tgt_len, tgt_len); True = mask out
    ) -> torch.Tensor: ...
```

Returns `output`: `float32`, shape `(batch, tgt_len, d_model)`.

Owned submodules (internal `nn.Module` state, constructed in `__init__`):
- `self.self_attn`: `MultiHeadAttention(h, d_model, d_k, d_v)` — masked self-attention.
- `self.cross_attn`: `MultiHeadAttention(h, d_model, d_k, d_v)` — encoder-decoder cross-attention.
- `self.ffn`: `FeedForwardNetwork(d_model, d_ff)` — position-wise feed-forward.
- `self.sublayer1`: `SublayerConnection(d_model, dropout)` — wraps self-attention.
- `self.sublayer2`: `SublayerConnection(d_model, dropout)` — wraps cross-attention.
- `self.sublayer3`: `SublayerConnection(d_model, dropout)` — wraps FFN.

Each `SublayerConnection.forward` takes a `sublayer` callable accepting one tensor and returning one tensor of shape `(batch, tgt_len, d_model)`. For the attention sublayers, the callable must close over the corresponding mask and (for cross-attention) `encoder_output` so that the single-argument signature is satisfied.

`src_mask` and `tgt_mask` follow the shared convention: boolean, `True` = mask out (set pre-softmax score to $-\infty$), broadcastable to `(batch, n_heads, seq_q, seq_k)`. `None` means no masking.

## Algorithm

1. Define a closure `self_attn_fn(t)` that calls `self.self_attn(query=t, key=t, value=t, mask=tgt_mask)` and returns its output. This implements masked self-attention with Q=K=V=x.
2. Apply the first residual sublayer: `x = self.sublayer1(x, self_attn_fn)`. This computes `LayerNorm(x + Dropout(self_attn(x)))`, yielding shape `(batch, tgt_len, d_model)`.
3. Define a closure `cross_attn_fn(t)` that calls `self.cross_attn(query=t, key=encoder_output, value=encoder_output, mask=src_mask)` and returns its output. This implements cross-attention with Q=x, K=V=encoder_output.
4. Apply the second residual sublayer: `x = self.sublayer2(x, cross_attn_fn)`, yielding shape `(batch, tgt_len, d_model)`.
5. Apply the third residual sublayer wrapping the FFN: `x = self.sublayer3(x, self.ffn)`. The FFN is an `nn.Module` and is called directly as the `sublayer` callable (it accepts one tensor, returns one tensor). This computes `LayerNorm(x + Dropout(self.ffn(x)))`, yielding shape `(batch, tgt_len, d_model)`.
6. Return `x`.

Shape-tracking table:

| Step | Input shape(s) | Output shape |
|------|----------------|--------------|
| 1 | `x (batch, tgt_len, d_model)` | `(batch, tgt_len, d_model)` |
| 2 | `x (batch, tgt_len, d_model)`, `sublayer1` | `x (batch, tgt_len, d_model)` |
| 3 | `x (batch, tgt_len, d_model)`, `encoder_output (batch, src_len, d_model)` | `(batch, tgt_len, d_model)` |
| 4 | `x (batch, tgt_len, d_model)`, `sublayer2` | `x (batch, tgt_len, d_model)` |
| 5 | `x (batch, tgt_len, d_model)`, `sublayer3`, `ffn` | `x (batch, tgt_len, d_model)` |

## Numerical Behavior

All computation is `float32`. No new precision-sensitive operations are introduced at this layer beyond those already present in the dependencies: `MultiHeadAttention` (scaling, masking with $-\infty$, softmax), `FeedForwardNetwork` (ReLU), and `SublayerConnection` (LayerNorm with $\epsilon=10^{-6}$, dropout scaling). The closures only route tensors; they do not alter dtype or values.

## Edge Cases & Failure Mode Analysis

- `tgt_mask` is `None`: no causal or padding masking in self-attention; `self.self_attn` receives `mask=None`. Valid for single-position or non-causal debug use.
- `src_mask` is `None`: no source padding masking in cross-attention; `self.cross_attn` receives `mask=None`. Valid when source sequences have no padding.
- `tgt_len == 1` (single-step decoding): all operations still valid; output shape `(batch, 1, d_model)`.
- `src_len` differs from `tgt_len`: permitted; cross-attention handles distinct query/key sequence lengths.
- All three `SublayerConnection` instances must be distinct objects with independent LayerNorm parameters; sharing a single instance across sublayers would tie parameters incorrectly.

Most dangerous failure mode: passing the wrong mask to the wrong attention sublayer — specifically, passing `src_mask` (shaped/broadcastable to `(batch, n_heads, tgt_len, src_len)`) into the self-attention call, or `tgt_mask` into the cross-attention call. If `src_len == tgt_len` in a test, the shapes will broadcast without error but the attention pattern will be silently wrong (causal masking applied to cross-attention, or source-padding masking applied to self-attention). A test must construct a case where `tgt_mask` and `src_mask` differ in their pattern (e.g., a causal `tgt_mask` with `True` above the diagonal and an all-`False` `src_mask`, or different `src_len`/`tgt_len`) and verify that swapping them changes the output — or, more directly, verify the output matches an independent recomputation that uses the correct mask assignment.

A second dangerous failure mode: constructing the cross-attention closure with `key=x, value=x` instead of `key=encoder_output, value=encoder_output`. This produces a degenerate second self-attention that still runs and yields a plausible-shaped output. A test must verify that the output depends on `encoder_output` (changing `encoder_output` changes the result) and that the output does not treat `x` as the cross-attention key/value.

## Acceptance Criteria

- Construct a `DecoderLayer` with default parameters. Feed `x` of shape `(2, 5, 512)`, `encoder_output` of shape `(2, 7, 512)`, `tgt_mask` of shape `(2, 1, 5, 5)` with a causal pattern (`True` above diagonal), `src_mask` of shape `(2, 1, 5, 7)` all `False`. Verify output shape is exactly `(2, 5, 512)` and dtype is `float32`.
- Verify the module owns exactly 3 `SublayerConnection` instances, 2 `MultiHeadAttention` instances, and 1 `FeedForwardNetwork` instance as distinct submodules (e.g., via `named_modules` or direct attribute inspection).
- With the module in eval mode (dropout disabled) and all sub-parameters controlled or fixed, set `tgt_mask` to a strict causal mask and verify that changing a value in `x` at position $j$ does not affect the output at any position $i < j$ (causality through the self-attention sublayer). This requires a single-layer isolation check.
- Verify cross-attention wiring: with the module in eval mode, perturb `encoder_output` and confirm the output changes; perturb only `x` at positions beyond the query window and confirm the cross-attention contribution is independent of `x` as key/value (i.e., `encoder_output` is used as K/V, not `x`).
- Verify mask wiring: use `tgt_len == src_len` with a causal `tgt_mask` (upper-triangular `True`) and an all-`False` `src_mask`. Confirm the output differs from the output obtained when `tgt_mask` and `src_mask` are swapped, demonstrating each mask reaches the correct attention sublayer.
- Verify FFN is the third sublayer and receives no mask: confirm the module has no path where `src_mask` or `tgt_mask` is passed to `self.ffn` (structural inspection of the forward logic / call graph).
- With `tgt_mask=None` and `src_mask=None`, verify the layer runs without error and produces output of shape `(batch, tgt_len, 512)`.

## Out of Scope

- Causal/padding mask construction — done upstream in `transformer_model`; this layer only receives and routes masks.
- Stacking $N$ decoder layers — handled by `decoder_stack`.
- Encoder self-attention layers — handled by `encoder_layer`.
- Final LayerNorm after the decoder stack — handled by `decoder_stack` or `transformer_model`.
- Parameter initialization strategy — this module constructs submodules with their default initializations.

## Open Questions

None.