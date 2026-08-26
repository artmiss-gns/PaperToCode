# Task: multi_head_attention

## Purpose
Multi-head attention module that projects queries, keys, and values into 8 parallel heads of dimension 64, applies scaled dot-product attention to each head independently, concatenates the results, and projects back to d_model=512 via an output projection. Serves as the attention sublayer for self-attention, masked self-attention, and cross-attention.

## Interface

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, h: int = 8, d_model: int = 512, d_k: int = 64, d_v: int = 64):
        ...

    def forward(
        self,
        query: torch.Tensor,   # float32, (batch, seq_q, d_model)
        key: torch.Tensor,     # float32, (batch, seq_k, d_model)
        value: torch.Tensor,   # float32, (batch, seq_k, d_model)
        mask: Optional[torch.Tensor] = None,  # bool, broadcastable to (batch, n_heads, seq_q, seq_k); True = mask out
    ) -> torch.Tensor:
        ...
```

Returns `output`: `float32`, shape `(batch, seq_q, d_model)`.

Parameters owned as `nn.Module` internal state:
- `w_q`: `nn.Linear(d_model, h * d_k)`, bias-free. Projects query into all heads.
- `w_k`: `nn.Linear(d_model, h * d_k)`, bias-free. Projects key into all heads.
- `w_v`: `nn.Linear(d_model, h * d_v)`, bias-free. Projects value into all heads.
- `w_o`: `nn.Linear(h * d_v, d_model)`, bias-free. Output projection.

The mask is passed through to `scaled_dot_product_attention` unmodified. The module does not insert a heads dimension into the mask; it relies on broadcasting of the caller-supplied mask (which is already shaped or broadcastable to `(batch, n_heads, seq_q, seq_k)`). If `mask` is `None`, no masking is applied.

The constructor parameter `h` determines the number of heads; `h * d_k` must equal `d_model` (512). This invariant is not asserted at runtime by default — see Open Questions.

## Algorithm

1. Assert `query.dtype == key.dtype == value.dtype == torch.float32`.
2. Assert `query.shape[-1] == key.shape[-1] == value.shape[-1] == d_model`.
3. Project inputs:
   - `q = self.w_q(query)`, shape `(batch, seq_q, h * d_k)`.
   - `k = self.w_k(key)`, shape `(batch, seq_k, h * d_k)`.
   - `v = self.w_v(value)`, shape `(batch, seq_k, h * d_v)`.
4. Reshape and transpose each to separate heads:
   - `q = q.view(batch, seq_q, h, d_k).transpose(1, 2)`, shape `(batch, h, seq_q, d_k)`.
   - `k = k.view(batch, seq_k, h, d_k).transpose(1, 2)`, shape `(batch, h, seq_k, d_k)`.
   - `v = v.view(batch, seq_k, h, d_v).transpose(1, 2)`, shape `(batch, h, seq_k, d_v)`.
   - Use `reshape` or ensure input tensors are contiguous before `view` if needed; `transpose` produces a non-contiguous tensor but this is acceptable for the matmul in `scaled_dot_product_attention`.
5. Call `scaled_dot_product_attention(q, k, v, mask=mask)`, which returns `(attn_output, attn_weights)`, where `attn_output` has shape `(batch, h, seq_q, d_v)`. Discard `attn_weights`.
6. Concatenate heads: transpose `attn_output` back via `attn_output.transpose(1, 2)`, yielding shape `(batch, seq_q, h, d_v)`, then reshape via `attn_output.reshape(batch, seq_q, h * d_v)`, yielding shape `(batch, seq_q, h * d_v)`.
7. Apply output projection: `output = self.w_o(attn_output)`, shape `(batch, seq_q, d_model)`.
8. Return `output`.

Shape-tracking table:

| Step | Input shape(s) | Output shape |
|------|----------------|--------------|
| 3 | `query (batch, seq_q, d_model)` | `q (batch, seq_q, h*d_k)` |
| 3 | `key (batch, seq_k, d_model)` | `k (batch, seq_k, h*d_k)` |
| 3 | `value (batch, seq_k, d_model)` | `v (batch, seq_k, h*d_v)` |
| 4 | `q (batch, seq_q, h*d_k)` | `q (batch, h, seq_q, d_k)` |
| 4 | `k (batch, seq_k, h*d_k)` | `k (batch, h, seq_k, d_k)` |
| 4 | `v (batch, seq_k, h*d_v)` | `v (batch, h, seq_k, d_v)` |
| 5 | `q, k, v, mask` | `attn_output (batch, h, seq_q, d_v)` |
| 6 | `attn_output (batch, h, seq_q, d_v)` | `attn_output (batch, seq_q, h*d_v)` |
| 7 | `attn_output (batch, seq_q, h*d_v)` | `output (batch, seq_q, d_model)` |

## Numerical Behavior
All computation is `float32`. The projection `nn.Linear` layers default to `float32` weight parameters; this module does not upcast. No step here introduces additional precision-sensitive operations beyond what `scaled_dot_product_attention` already handles (scaling, masking, softmax). The reshape/transpose steps are view operations with no numerical effect.

## Edge Cases & Failure Mode Analysis
- `mask is None`: no masking applied; pass `None` through to `scaled_dot_product_attention`.
- `mask` shaped `(batch, 1, seq_q, seq_k)` or `(batch, n_heads, seq_q, seq_k)`: both are broadcastable to `(batch, n_heads, seq_q, seq_k)` and must be passed through unmodified without inserting or removing a heads dimension.
- `seq_q == 1` (single query position, e.g., decoding step): output shape is `(batch, 1, d_model)`; no special handling required.
- `seq_k == 1`: attention reduces to a single key/value position; output is valid as long as that position is not masked out.
- `h * d_k != d_model`: the reshape in step 4 would silently produce wrong results or a runtime error depending on input contiguity. See Open Questions.

Most dangerous failure mode: incorrect head-splitting order during the reshape in step 4. If the projection output `(batch, seq, h * d_k)` is reshaped as `.view(batch, seq, d_k, h)` instead of `.view(batch, seq, h, d_k)` (and correspondingly for the transpose axis), the code still runs without error — every dimension matches numerically — but the heads are formed from interleaved slices of the projection output rather than contiguous blocks. This produces plausible, non-degenerate outputs that are silently wrong: each "head" attends over a mixture of feature dimensions that does not correspond to the learned projection, and gradients still flow, so training proceeds but converges to a different (worse) solution. A test must verify the head-splitting semantics by setting up a known projection (e.g., block-diagonal or identity) and checking that each head's input is a specific contiguous slice of the projection output, not just that the output shape is correct.

## Acceptance Criteria
- Construct `MultiHeadAttention(h=8, d_model=512, d_k=64, d_v=64)`. Feed `query`, `key`, `value` each of shape `(2, 10, 512)`, `mask=None`. Assert output shape is exactly `(2, 10, 512)` and dtype is `float32`.
- With all projection weights set to identity-appropriate values: set `w_q.weight`, `w_k.weight`, `w_v.weight` to identity matrices of shape `(512, 512)`, and `w_o.weight` to identity of shape `(512, 512)`. Feed `query = key = value = x` for some `float32` tensor `x` of shape `(1, 4, 512)`, `mask=None`. The output must equal `scaled_dot_product_attention` applied to the identity-projected, head-split inputs; i.e., verify by independently recomputing: reshape `x` to `(1, 8, 4, 64)`, call `scaled_dot_product_attention` with `mask=None`, transpose and reshape back, and compare to the module output with a tolerance of `1e-5` relative / `1e-6` absolute.
- Verify head-splitting correctness: construct `x` of shape `(1, 2, 512)` where the projection output `q = w_q(x)` has known distinct values per head block. With identity weights, set `x` so that head `i`'s slice `[i*64:(i+1)*64]` of each position is filled with the constant `i`. After running the module with `query=key=value=x`, `mask=None`, check (by the independent recomputation path above) that head `i` receives the constant `i` block — i.e., the attention output for head `i` is a function of the `i`-th 64-dim slice, not a mixture of slices. This catches the interleaved-head failure mode.
- Feed a `mask` of shape `(batch, 1, seq_q, seq_k)` with all `False` (no masking) and verify the output matches the `mask=None` case within tolerance.
- Feed a `mask` that masks out all key positions for one query position (entire row `True`) and verify the output for that query position is finite (no NaN), consistent with `scaled_dot_product_attention`'s documented behavior of producing a uniform distribution over an all-masked row.
- Feed `seq_q=1` (shape `(1, 1, 512)`) and verify output shape is `(1, 1, 512)`.

## Out of Scope
- Causal mask construction: callers (decoder layer / decoder stack) supply the mask; this module does not generate it.
- Padding mask construction: callers supply padding-derived masks; this module passes them through.
- Weight initialization strategy: the module defines its parameters but does not impose a specific initialization; `nn.Linear` default initialization applies unless the caller overrides.
- Dropout: no dropout is applied inside this module. Dropout on sublayer outputs is handled by `sublayer_connection`.
- Returning attention weights: only the output tensor is returned, per the Interface. The attention weights from `scaled_dot_product_attention` are discarded.

## Open Questions
- Should the module assert `h * d_k == d_model` at construction time? The design assumes `h=8, d_k=64, d_model=512` so the product holds, but the constructor accepts the parameters separately. A silent mismatch would cause a runtime error in `w_o`'s input dimension rather than a clear construction-time message. Flagging whether to add the assertion; the spec above does not add it, matching the design's silence.