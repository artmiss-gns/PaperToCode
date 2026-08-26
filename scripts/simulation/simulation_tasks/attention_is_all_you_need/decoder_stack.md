# Task: decoder_stack

## Purpose
Stacks $N=6$ independent `DecoderLayer` instances and applies them sequentially to the target representation, with each layer cross-attending to the same encoder output. Sits between `decoder_layer` (single layer) and `transformer_model` (full assembly).

## Interface
```python
class DecoderStack(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        h: int = 8,
        d_k: int = 64,
        d_v: int = 64,
        d_ff: int = 2048,
        dropout: float = 0.1,
        N: int = 6,
    ) -> None: ...

    def forward(
        self,
        x: torch.Tensor,                  # float32, (batch, tgt_len, d_model)
        encoder_output: torch.Tensor,     # float32, (batch, src_len, d_model)
        src_mask: Optional[torch.Tensor] = None,  # bool, broadcastable to (batch, n_heads, tgt_len, src_len); True = mask out
        tgt_mask: Optional[torch.Tensor] = None,  # bool, bool, broadcastable to (batch, n_heads, tgt_len, tgt_len); True = mask out
    ) -> torch.Tensor: ...
```

Returns `output`: `float32`, shape `(batch, tgt_len, d_model)`.

`N` is the number of decoder layers; each layer is a `DecoderLayer` constructed with the same `d_model, h, d_k, d_v, d_ff, dropout` values. All layers share the same hyperparameters but own independent parameters. `src_mask` and `tgt_mask` are passed unchanged to every layer. `None` masks mean no masking (passed through as `None` to each layer).

## Algorithm
1. In `__init__`, construct `self.layers = nn.ModuleList([DecoderLayer(d_model, h, d_k, d_v, d_ff, dropout) for _ in range(N)])`.
2. In `forward`, initialize `x` as the input tensor.
3. For each `layer` in `self.layers`, in order (index 0 to N-1): `x = layer(x, encoder_output, src_mask, tgt_mask)`.
4. Return `x`.

Shape-tracking table:

| Step | Input shape(s) | Output shape |
|------|----------------|--------------|
| 1 | constructor args | `self.layers`: list of 6 `DecoderLayer` |
| 2 | `x (batch, tgt_len, d_model)` | `x (batch, tgt_len, d_model)` |
| 3 | `x (batch, tgt_len, d_model)`, `encoder_output (batch, src_len, d_model)`, `src_mask`, `tgt_mask` | `x (batch, tgt_len, d_model)` per iteration |
| 4 | `x (batch, tgt_len, d_model)` | `output (batch, tgt_len, d_model)` |

## Numerical Behavior
All computation is `float32`. No new precision-sensitive operations are introduced at this level; the stack only sequences `DecoderLayer` calls, each of which internally handles its own precision-sensitive ops (attention scaling, masking, softmax, LayerNorm). No dtype conversion is performed between layers.

## Edge Cases & Failure Mode Analysis
- `N=0`: `self.layers` is empty; `forward` returns the input `x` unchanged with shape `(batch, tgt_len, d_model)`. This is a valid construction (though not used by the paper's default $N=6$).
- `src_mask=None` and/or `tgt_mask=None`: both passed as `None` to every layer; no masking applied.
- `src_len == 0`: `encoder_output` has shape `(batch, 0, d_model)`; cross-attention will produce zero/NaN outputs — this is a dependency-level concern, not handled by the stack.
- All 6 layers must use independent parameters; reusing a single `DecoderLayer` instance 6 times would share parameters and is incorrect.

Most dangerous failure mode: Using `nn.ModuleList` but then iterating with a Python list comprehension or copy that accidentally reuses the same `DecoderLayer` instance across all 6 positions, producing a stack with shared parameters across all layers. This would not crash and would produce plausible output shapes, but would drastically reduce model capacity. A test must verify that each of the 6 layers has distinct parameter tensors (e.g., mutating one layer's weights does not affect the others), not merely that `len(self.layers) == 6`.

## Acceptance Criteria
- Construct `DecoderStack()` with defaults and forward random `x` of shape `(2, 10, 512)` and `encoder_output` of shape `(2, 8, 512)`; assert output shape is exactly `(2, 10, 512)` and dtype is `float32`.
- Construct `DecoderStack(N=6)` and assert `len(list(self.layers)) == 6` and that each element is a `DecoderLayer` instance.
- Assert that all 6 layers have independent parameters: zero out the parameters of `self.layers[0]`, then verify `self.layers[1].self_attn.w_q.weight` is unchanged relative to its value before the zeroing (i.e., distinct tensor objects, no shared memory).
- Verify sequential application: with `N=1`, the stack output equals `DecoderLayer` applied directly to the same inputs (within `float32` tolerance), using the same random seed for layer construction.
- Pass a known `tgt_mask` and `src_mask` and verify they reach each layer by checking that each layer's `forward` receives the identical mask object (e.g., via monkeypatching `DecoderLayer.forward` to record received mask arguments).
- With `N=0`, assert output equals input `x` exactly (same shape and values).

## Out of Scope
- Single decoder layer internals (handled by `decoder_layer`).
- Embedding, positional encoding, and final linear projection (handled by `transformer_model`).
- Mask construction (causal mask, padding mask) — masks are produced upstream and passed in.
- Encoder stack construction and execution.

## Open Questions
None.