# Task: feed_forward_network

## Purpose
Implements the position-wise feed-forward network (FFN) from Section 3.3 of the Transformer paper. It applies two learned linear transformations with a ReLU activation in between, independently and identically at each sequence position. Sits between the attention sublayers inside each encoder and decoder layer.

## Interface
```python
class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int = 512, d_ff: int = 2048) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

Parameters:
- `d_model`: input and output feature dimension. Default `512`.
- `d_ff`: inner hidden dimension. Default `2048`.

`forward` input:
- `x`: `float32` tensor of shape `(batch, seq_len, d_model)`.

`forward` output:
- `output`: `float32` tensor of shape `(batch, seq_len, d_model)`, the transformed tensor.

The module owns its parameters internally as `nn.Linear` submodules: `w_1` of shape `(d_ff, d_model)` with bias `(d_ff,)`, and `w_2` of shape `(d_model, d_ff)` with bias `(d_model,)`. No caller-supplied parameters.

## Algorithm
1. Apply the first linear transformation: `h = self.w_1(x)`, computing `xW_1^T + b_1` over the last dimension. Output `h` has shape `(batch, seq_len, d_ff)`.
2. Apply ReLU elementwise: `a = F.relu(h)`, i.e. `a = max(0, h)`.
3. Apply the second linear transformation: `output = self.w_2(a)`, computing `aW_2^T + b_2` over the last dimension. Output has shape `(batch, seq_len, d_model)`.
4. Return `output`.

Shape-tracking table:

| Step | Input shape | Output shape |
|------|-------------|--------------|
| 1. `w_1(x)` | `(batch, seq_len, d_model)` | `(batch, seq_len, d_ff)` |
| 2. `F.relu(h)` | `(batch, seq_len, d_ff)` | `(batch, seq_len, d_ff)` |
| 3. `w_2(a)` | `(batch, seq_len, d_ff)` | `(batch, seq_len, d_model)` |

## Numerical Behavior
All computation in `float32`. ReLU is numerically stable. No exponentials, softmaxes, divisions, or large-negative masking occur. Nothing in this task is precision-sensitive beyond the default `float32` requirement.

## Edge Cases & Failure Mode Analysis
- `seq_len == 0`: input shape `(batch, 0, d_model)`; output must be `(batch, 0, d_model)`. Both `nn.Linear` calls handle this natively; do not add special handling that changes the shape.
- `batch == 1` or `batch > 1`: behavior identical; the linear layers operate over the last dimension only, so batching is automatic.
- Mixed or non-`float32` input dtype: the module's parameters are `float32`; input must be `float32`. No implicit cast is required by the spec.
- Most dangerous failure mode: applying the linear transformation over the wrong dimension (e.g., transposing so that `seq_len` or `batch` is treated as the feature dimension). This would still produce a tensor of shape `(batch, seq_len, d_model)` if dimensions happen to align numerically but would compute a semantically wrong, position-mixing transformation rather than the required independent-per-position FFN. A test must verify that two inputs differing only at one position produce outputs differing only at that same position, and that the same input vector at two different positions yields the same output vector at those positions.

## Acceptance Criteria
- Given input of shape `(2, 10, 512)`, the output has shape exactly `(2, 10, 512)` and dtype `float32`.
- The intermediate value after ReLU and before the second linear layer's bias addition is non-negative everywhere. Verify by constructing an input that yields negative pre-ReLU activations (e.g., all-zero input, since biases may be negative after init is not guaranteed; instead feed a known large-negative input) and checking the post-ReLU pre-`w_2`-bias tensor has no negative entries. Alternatively, reconstruct the full FFN by hand from the two `nn.Linear` weight/bias attributes and confirm `output == w_2(F.relu(w_1(x)))` within `float32` tolerance, which transitively covers the non-negativity of the ReLU stage.
- Position independence: construct an input of shape `(1, 3, 512)` where all three positions hold the identical vector `v`. The three output vectors (one per position) must be elementwise equal within `float32` tolerance.
- Position non-mixing: construct an input of shape `(1, 3, 512)`. Modify only position index 1, leaving positions 0 and 2 unchanged. The output at positions 0 and 2 must be unchanged (within tolerance) relative to the unmodified-input output at those positions; only the output at position 1 may differ.
- The module exposes exactly four parameter tensors: `w_1.weight` `(2048, 512)`, `w_1.bias` `(2048,)`, `w_2.weight` `(512, 2048)`, `w_2.bias` `(512,)`, all `float32`.

## Out of Scope
- Residual connection and LayerNorm: handled by `sublayer_connection`, not here.
- Dropout: not applied inside the FFN; the only dropout in the residual path is applied by `sublayer_connection`.
- Composition into encoder/decoder layers: handled by `encoder_layer` and `decoder_layer`.
- Initialization of weights: not specified by this task; default PyTorch `nn.Linear` initialization is acceptable unless overridden by a separate initialization task.

## Open Questions
None.