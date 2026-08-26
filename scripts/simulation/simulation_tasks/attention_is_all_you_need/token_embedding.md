# Task: token_embedding

## Purpose
A learned token embedding layer that maps integer token IDs to dense vectors of dimension $d_{\text{model}}=512$, scales the lookup output by $\sqrt{d_{\text{model}}}$, and exposes its raw (unscaled) weight matrix for sharing with the pre-softmax output projection in `transformer_model`.

## Interface

```python
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 512):
        ...
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        ...
    @property
    def weight(self) -> torch.Tensor:
        ...
```

`token_ids`: `int64` tensor of shape `(batch, seq_len)`, values in `[0, vocab_size)`. `vocab_size` is the number of rows in the embedding matrix; it is a configuration parameter (37000 for En-De, 32000 for En-Fr), passed at construction time, not hardcoded. `d_model` defaults to 512.

`forward` returns `embedded`: `float32` tensor of shape `(batch, seq_len, d_model)`, equal to the looked-up rows of the raw weight matrix multiplied by $\sqrt{d_{\text{model}}}$.

`weight` is the raw embedding parameter matrix of shape `(vocab_size, d_model)`, dtype `float32`, as an `nn.Parameter` (or a property returning it). It is the unscaled matrix; the $\sqrt{d_{\text{model}}}$ factor is applied only in `forward`, never baked into the stored parameter. This same object must be reusable by `transformer_model` as the pre-softmax output projection (used transposed, unscaled), so the scaling is not double-applied.

## Algorithm

1. In `__init__`, create the embedding parameter as `nn.Parameter` of shape `(vocab_size, d_model)`, dtype `float32`. Initialize it using `nn.init.xavier_uniform_` (standard for the Transformer embeddings).
2. In `forward`, take `token_ids` of shape `(batch, seq_len)`, dtype `int64`.
3. Look up rows: `lookup = self.weight[token_ids]`, producing a `float32` tensor of shape `(batch, seq_len, d_model)`. This is the raw, unscaled embedding.
4. Scale: `embedded = lookup * math.sqrt(d_model)`.
5. Return `embedded`.
6. Expose `weight` as the raw `nn.Parameter` (unscaled). Implement via `nn.Embedding`-style direct parameter ownership or a `@property` returning the stored `nn.Parameter`; either way, `self.weight` must return the same parameter object every call so `transformer_model` can bind its output projection to it by reference.

## Numerical Behavior
All computation in `float32`. The only precision-sensitive operation is the multiplication by `math.sqrt(d_model)` = `math.sqrt(512)`, a constant scalar multiplication; no large-magnitude interactions, exponentials, or divisions. Standard float32 behavior is sufficient; no special accumulation needed.

## Edge Cases & Failure Mode Analysis
- `token_ids` containing any value `>= vocab_size` or `< 0`: out-of-bounds index. Behavior is undefined by the paper; rely on PyTorch indexing to raise. Do not add silent clamping.
- Empty sequence dimension (`seq_len == 0`): `forward` must return shape `(batch, 0, d_model)` without error.
- `weight` must be the same object returned on every access so downstream weight sharing binds by reference, not by value copy.
- `vocab_size` and `d_model` are runtime config; do not hardcode 512 or a vocab constant inside the module logic (the default for `d_model` is 512, but `vocab_size` has no default).

Most dangerous failure mode: applying the $\sqrt{d_{\text{model}}}$ scale to the stored `nn.Parameter` itself (e.g., scaling at init or storing a pre-scaled buffer) rather than only in `forward`. This produces correct-looking `forward` output but silently corrupts the shared output projection in `transformer_model`, which expects the raw unscaled matrix. A test must verify that `forward(token_ids)[b, t] == weight[id] * sqrt(d_model)` (scale applied exactly once, in forward) and that mutating `weight` in place changes subsequent `forward` output (confirming the returned `weight` is the live parameter, not a copy).

## Acceptance Criteria
- Construct `TokenEmbedding(vocab_size=10, d_model=512)`.
- Verify `weight` (via `self.weight`) has shape `(10, 512)`, dtype `float32`, and is an `nn.Parameter` (i.e., appears in `list(module.parameters())`).
- For a known `token_ids` tensor (e.g., `[[0, 5, 9]]`), verify `forward(token_ids)` has shape `(1, 3, 512)`, dtype `float32`, and that for every position, `output[b, t, :]` equals `weight[token_ids[b, t]] * math.sqrt(512)` to within a tolerance of `1e-5` (relative or absolute).
- Verify the scaling is applied exactly once: the stored `weight` rows must equal the forward output divided by `math.sqrt(512)` (i.e., `weight` is unscaled).
- Verify identity: calling `self.weight` twice returns the same object (`is` check), confirming reference stability for weight sharing.
- Verify in-place mutation of `weight` changes subsequent `forward` output (e.g., zero a row and confirm the corresponding output row becomes zero), confirming `weight` is the live parameter.
- Verify empty-sequence input `token_ids` of shape `(2, 0)` returns shape `(2, 0, 512)` without error.

## Out of Scope
- Positional encoding addition (handled in `positional_encoding` / `transformer_model`).
- Dropout on embeddings (handled in `transformer_model`).
- The pre-softmax output projection itself (handled in `transformer_model`; this task only exposes the raw `weight` for sharing).
- Token ID validation or padding-mask logic (not part of this layer).

## Open Questions
None.