# Task: scaled_dot_product_attention

## Purpose
Computes scaled dot-product attention as defined in Section 3.2.1 of the Transformer paper. This is the lowest-level attention primitive used by `multi_head_attention`; it contains no learnable parameters.

## Interface
Function signature:

```python
def scaled_dot_product_attention(
    query: torch.Tensor,   # float32, (batch, n_heads, seq_q, d_k)
    key: torch.Tensor,     # float32, (batch, n_heads, seq_k, d_k)
    value: torch.Tensor,   # float32, (batch, n_heads, seq_k, d_v)
    mask: Optional[torch.Tensor] = None,  # bool, broadcastable to (batch, n_heads, seq_q, seq_k); True = mask out
) -> Tuple[torch.Tensor, torch.Tensor]:
    ...
```

Returns a tuple `(output, attention_weights)`:
- `output`: `float32`, shape `(batch, n_heads, seq_q, d_v)`.
- `attention_weights`: `float32`, shape `(batch, n_heads, seq_q, seq_k)`, the post-softmax, post-mask weights used to produce `output`.

Invariants: `query.shape[-1] == key.shape[-1]` (both `d_k`). `key.shape[-2] == value.shape[-2]` (both `seq_k`). All three inputs are `float32`. `mask`, when not `None`, is a boolean tensor broadcastable to `(batch, n_heads, seq_q, seq_k)`; positions where `mask` is `True` are excluded from attention. When `mask` is `None`, no masking is applied. This function performs no parameter lookup and owns no state; it is a pure tensor operation (may be a free function or a static method).

## Algorithm
1. Assert `query.dtype == key.dtype == value.dtype == torch.float32`.
2. Assert `query.shape[-1] == key.shape[-1]` and `key.shape[-2] == value.shape[-2]`.
3. Compute scaled scores: `scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)`, where `d_k = query.shape[-1]`. This yields `scores` of shape `(batch, n_heads, seq_q, seq_k)`.
4. If `mask is not None`:
   a. Convert mask semantics: `mask` is `True` where positions must be excluded. Broadcast `mask` to `scores.shape` is unnecessary; rely on PyTorch broadcasting in the next step.
   b. Compute `scores = scores.masked_fill(mask, -1e9)`. Use the literal large negative constant `-1e9`, not `float('-inf')`, to avoid NaN after softmax.
5. Compute `attention_weights = torch.softmax(scores, dim=-1)`.
6. Compute `output = torch.matmul(attention_weights, value)`, shape `(batch, n_heads, seq_q, d_v)`.
7. Return `(output, attention_weights)`.

Shape-tracking table:

| Step | Input shape(s) | Output shape |
|------|----------------|--------------|
| 3 | `query (batch, n_heads, seq_q, d_k)`, `key (batch, n_heads, seq_k, d_k)` | `scores (batch, n_heads, seq_q, seq_k)` |
| 4 | `scores (batch, n_heads, seq_q, seq_k)`, `mask broadcastable` | `scores (batch, n_heads, seq_q, seq_k)` |
| 5 | `scores (batch, n_heads, seq_q, seq_k)` | `attention_weights (batch, n_heads, seq_q, seq_k)` |
| 6 | `attention_weights (batch, n_heads, seq_q, seq_k)`, `value (batch, n_heads, seq_k, d_v)` | `output (batch, n_heads, seq_q, d_v)` |

## Numerical Behavior
All computation is `float32`. The scaling by `1/sqrt(d_k)` (with `d_k=64`, so factor `0.125`) is precision-sensitive: omitting it leaves raw dot products of `d_k`-dimensional vectors whose magnitudes can push softmax into saturation, producing near-zero gradients during training. The mask fill must use a finite large negative constant (`-1e9`), not `-inf`: when an entire row of `scores` is masked (all keys excluded for one query position), softmax over `[-inf, ..., -inf]` yields NaN, whereas softmax over `[-1e9, ..., -1e9]` yields a uniform distribution — the design's Check condition treats the all-masked-row case as acceptable (uniform, NaN-free) rather than requiring a zero-sum.

## Edge Cases & Failure Mode Analysis
- `mask is None`: skip masking entirely; behavior is plain scaled dot-product attention.
- `mask` has fewer dimensions than `scores` (e.g., `(batch, 1, 1, seq_k)` for a source padding mask): must broadcast correctly via `masked_fill`.
- A query row fully masked (all `seq_k` positions `True`): softmax over a row of all `-1e9` yields a uniform distribution `1/seq_k`; `output` for that row is the mean of all values. Must not produce NaN.
- `seq_k == 0` or `seq_q == 0`: degenerate; matmul/softmax behavior follows PyTorch defaults. Not a targeted case.
- dtype mismatch (e.g., `query` float64): the assertion in step 1 must reject it rather than silently upcasting.

Most dangerous failure mode: using `float('-inf')` (or `torch.finfo(torch.float32).min`) instead of the finite `-1e9` for the mask fill. For partially-masked rows this produces identical, correct-looking output, so it passes casual tests. It only diverges on the fully-masked-row case, where it silently yields NaN weights and NaN output that propagate downstream. A test must construct an input where every key is masked for at least one query position and assert that the corresponding `attention_weights` row contains no NaN and that the corresponding `output` row contains no NaN.

## Acceptance Criteria
- No-mask correctness: given deterministic `float32` `query (1, 1, 2, 64)`, `key (1, 1, 3, 64)`, `value (1, 1, 3, 64)` with `mask=None`, compute `expected = softmax(matmul(query, key.transpose(-2,-1)) / sqrt(64)) @ value` via an independent PyTorch path; assert `output` matches `expected` to relative tolerance `1e-4` (absolute tolerance `1e-5`) and `attention_weights` matches the independent softmax to the same tolerance.
- Output shape: for `query (2, 8, 5, 64)`, `key (2, 8, 7, 64)`, `value (2, 8, 7, 64)`, assert `output.shape == (2, 8, 5, 64)` and `attention_weights.shape == (2, 8, 5, 7)`.
- Mask application: given `query (1,1,1,64)`, `key (1,1,4,64)`, `value (1,1,4,64)`, and `mask = torch.tensor([[[[False, True, True, True]]]])` (only key 0 attendable), assert `attention_weights[0,0,0]` is `[1.0, 0.0, 0.0, 0.0]` to tolerance `1e-6`, and `output[0,0,0]` equals `value[0,0,0]` to tolerance `1e-5`.
- Fully-masked-row safety: given `mask` that is `True` for every key position for one query row, assert `torch.isnan(attention_weights).any() == False` and `torch.isnan(output).any() == False` for that row; assert the masked-out weight positions (where mask was `True`) are each `<= 1e-6` (effectively zero) in the partially-masked case, and that the fully-masked row is uniform `1/seq_k` within `1e-5`.
- Broadcast mask: given a source-padding-style `mask` of shape `(batch, 1, 1, seq_k)` with some `True` entries, assert output shape is unchanged and that masked key positions correspond to `attention_weights` entries `<= 1e-6`.
- dtype guard: passing a `float64` tensor for any of `query`/`key`/`value` must raise (AssertionError or TypeError), not silently produce a `float64` output.
- No learnable parameters: the function registers no `nn.Parameter` and has no trainable state; verify via `list(model.parameters())` being empty if implemented as an `nn.Module` (if a free function, this criterion is trivially satisfied).

## Out of Scope
- Splitting `d_model` into heads, per-head linear projections, and recombining heads: handled by `multi_head_attention`.
- Constructing or applying padding/causal masks: the caller supplies `mask`; this function only applies it.
- Any residual connection, dropout, or LayerNorm.
- Any caching of `K`/`V` for incremental decoding.
- Attention over `d_model`-dimensional inputs directly; this function operates on already-split per-head tensors of dimension `d_k` / `d_v`.

## Open Questions
None. All dimensions and constants are pinned by Shared Conventions (`d_k=64`, mask convention `True`=mask out, `float32`, finite `-1e9` mask fill).