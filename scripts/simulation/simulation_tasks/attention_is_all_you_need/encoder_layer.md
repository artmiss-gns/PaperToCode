# Task: encoder_layer

## Purpose

A single Transformer encoder layer that applies two sublayers — multi-head self-attention and a position-wise feed-forward network — each wrapped in a residual connection with dropout and layer normalization (post-norm). Stacked $N=6$ times to form the full encoder.

## Interface

```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model: int = 512, h: int = 8, d_k: int = 64, d_v: int = 64, d_ff: int = 2048, dropout: float = 0.1):
        ...

    def forward(
        self,
        x: torch.Tensor,          # float32, (batch, seq_len, d_model)
        src_mask: Optional[torch.Tensor] = None,  # bool, broadcastable to (batch, n_heads, seq_len, seq_len); True = mask out
    ) -> torch.Tensor:
        ...
```

`__init__` parameters:
- `d_model`: model dimension, default `512`. Passed to `MultiHeadAttention`, `FeedForwardNetwork`, and both `SublayerConnection` instances.
- `h`, `d_k`, `d_v`: attention head configuration, defaults `8`, `64`, `64`. Passed to `MultiHeadAttention`.
- `d_ff`: feed-forward inner dimension, default `2048`. Passed to `FeedForwardNetwork`.
- `dropout`: dropout probability, default `0.1`. Passed to both `SublayerConnection` instances.

`forward` inputs:
- `x`: `float32` tensor of shape `(batch, seq_len, d_model)` — input from the previous encoder layer or the embedding+positional-encoding sum.
- `src_mask`: `bool` tensor broadcastable to `(batch, n_heads, seq_len, seq_len)` or `None`. `True` = mask out (exclude from attention). When `None`, no masking is applied. Passed unmodified to the self-attention sublayer.

Return:
- `output`: `float32` tensor of shape `(batch, seq_len, d_model)` — the layer output.

The module owns its parameters internally via composed submodules: one `MultiHeadAttention` (`self.self_attn`), one `FeedForwardNetwork` (`self.ffn`), and two independent `SublayerConnection` instances (`self.sublayer1`, `self.sublayer2`). Each `SublayerConnection` has its own `LayerNorm` parameters; they are not shared.

## Algorithm

1. In `__init__`, construct submodules:
   - `self.self_attn = MultiHeadAttention(h=h, d_model=d_model, d_k=d_k, d_v=d_v)`.
   - `self.ffn = FeedForwardNetwork(d_model=d_model, d_ff=d_ff)`.
   - `self.sublayer1 = SublayerConnection(d_model=d_model, dropout=dropout)` — wraps the self-attention sublayer.
   - `self.sublayer2 = SublayerConnection(d_model=d_model, dropout=dropout)` — wraps the feed-forward sublayer.

2. In `forward`, apply the self-attention sublayer via `SublayerConnection`:
   - `attn_out = self.sublayer1(x, lambda q: self.self_attn(query=q, key=q, value=q, mask=src_mask))`.
   - The query, key, and value are all the same tensor `x` (self-attention). The lambda receives the sublayer input from `SublayerConnection` (which is `x`) and passes it as query, key, and value.
   - `src_mask` is forwarded to `MultiHeadAttention` as the `mask` argument.

3. Apply the feed-forward sublayer via the second `SublayerConnection`:
   - `output = self.sublayer2(attn_out, self.ffn)`.
   - `self.ffn` is passed directly as the `sublayer` callable; `FeedForwardNetwork.forward(x)` takes a single tensor argument, matching the `SublayerConnection` sublayer signature.

4. Return `output`.

Shape-tracking table:

| Step | Input shape(s) | Output shape |
|------|----------------|--------------|
| 2 | `x (batch, seq_len, d_model)`, `src_mask` | `attn_out (batch, seq_len, d_model)` |
| 3 | `attn_out (batch, seq_len, d_model)` | `output (batch, seq_len, d_model)` |

## Numerical Behavior

All computation is `float32`. No precision-sensitive operations are introduced in this task beyond those already handled by `MultiHeadAttention` (scaled dot-product, masking, softmax), `FeedForwardNetwork` (ReLU, stable), and `SublayerConnection` (LayerNorm variance division with $\epsilon=10^{-6}$, dropout scaling). The `src_mask` additive masking ($-\infty$ pre-softmax) occurs inside `MultiHeadAttention`, not here.

## Edge Cases & Failure Mode Analysis

- `src_mask` is `None`: no masking is applied; `None` is passed through to `MultiHeadAttention`, which handles the unmasked case.
- `src_mask` has shape `(batch, 1, 1, seq_len)` (source padding mask only): must broadcast correctly to `(batch, n_heads, seq_len, seq_len)` inside `MultiHeadAttention` — this is the caller's responsibility, but this module must not reshape or alter the mask.
- `seq_len == 1`: self-attention with a single position; output shape is `(batch, 1, d_model)`. Must not crash.
- Two `SublayerConnection` instances must have independent `LayerNorm` parameters: `self.sublayer1.norm.weight` and `self.sublayer2.norm.weight` are distinct parameter tensors, not aliased.

Most dangerous failure mode: passing the same `x` tensor as query/key/value but accidentally feeding the sublayer input from step 2's output into step 2's attention call (i.e., using `attn_out` instead of `x` as the attention input, or passing a stale/captured variable). More concretely, the lambda closure `lambda q: self.self_attn(q, q, q, mask=src_mask)` must use its argument `q` (the value supplied by `SublayerConnection`) for all three of query, key, and value — not a free variable captured from the enclosing scope. If the coder writes `lambda q: self.self_attn(x, x, x, mask=src_mask)` (capturing `x` directly), the output would still have the correct shape and appear plausible, but the residual connection would compute `LayerNorm(x + Dropout(Attn(x)))` instead of the correct `LayerNorm(x + Dropout(Attn(q)))` — these are numerically identical only because `SublayerConnection` passes `x` as `q`, but the captured-variable version would silently break if `SublayerConnection`'s implementation ever pre-processes its input. A test should verify that the attention sublayer's input is exactly the residual source by checking that the output equals an independent recomputation using the documented formula `LayerNorm(x + Dropout(MHA(x, x, x, src_mask)))`.

## Acceptance Criteria

- Construct `EncoderLayer()` with default parameters. Create input `x` of shape `(2, 10, 512)`, `float32`. Call `forward(x, src_mask=None)`. Verify output shape is exactly `(2, 10, 512)` and dtype is `float32`.
- Construct with `src_mask` of shape `(2, 1, 1, 10)` with some positions set to `True` (masked). Verify the call succeeds and output shape is `(2, 10, 512)`. Additionally verify that changing a mask value from `False` to `True` at a key position changes the output at the corresponding query positions (i.e., masking is actually wired through to attention, not silently dropped).
- Verify that `self.sublayer1` and `self.sublayer2` are distinct `SublayerConnection` instances with separate `LayerNorm` parameter tensors: `encoder_layer.sublayer1.norm is not encoder_layer.sublayer2.norm` and `encoder_layer.sublayer1.norm.weight.data_ptr() != encoder_layer.sublayer2.norm.weight.data_ptr()`.
- Verify the module contains exactly one `MultiHeadAttention` and one `FeedForwardNetwork` submodule (e.g., via checking `isinstance` counts among `self.children()`), confirming both sublayers are present and neither is duplicated or missing.
- Set the module to `eval()` mode. Feed the same `x` twice with the same `src_mask`. Verify the two outputs are bitwise identical (deterministic in eval mode with dropout disabled).
- Set the module to `train()` mode with a fixed manual seed. Feed the same `x` twice with the same `src_mask`. Verify the two outputs differ (dropout is active in the residual path, not disabled).
- Verify self-attention uses Q=K=V=x: construct an `EncoderLayer`, replace its `self_attn` with a mock/wrapper that records the query, key, and value arguments it receives, call `forward(x, src_mask=None)`, and confirm the recorded query, key, and value are all identical to `x` (same data and shape). Confirm the recorded `mask` equals `src_mask`.
- Verify the FFN sublayer receives the output of the self-attention sublayer: replace `self.ffn` with a recording wrapper, call `forward(x, src_mask=None)`, and confirm the input received by the FFN equals the output produced by `self.sublayer1` (independent recomputation path).

## Out of Scope

- Stacking $N$ encoder layers into `encoder_stack` — that is a separate task.
- Constructing or applying positional encoding or token embeddings — handled by `transformer_model`.
- Generating or computing the `src_mask` (padding mask) — the caller's responsibility.
- The `MultiHeadAttention`, `FeedForwardNetwork`, and `SublayerConnection` internal implementations — this task only composes them.

## Open Questions

None.