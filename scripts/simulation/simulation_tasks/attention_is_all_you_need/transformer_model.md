# Task: transformer_model

## Purpose

The top-level Transformer model that assembles the encoder stack, decoder stack, shared token embeddings, positional encodings, and output projection into a single `nn.Module`. It takes source and target token IDs, constructs attention masks, runs the full encoder-decoder forward pass, and produces next-token logits over the vocabulary.

## Interface

```python
class TransformerModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        h: int = 8,
        d_k: int = 64,
        d_v: int = 64,
        d_ff: int = 2048,
        N: int = 6,
        dropout: float = 0.1,
        max_seq_len: int = 5000,
        pad_id: Optional[int] = None,
    ):
        ...

    def forward(
        self,
        src_tokens: torch.Tensor,   # int64, (batch, src_len), values in [0, vocab_size)
        tgt_tokens: torch.Tensor,   # int64, (batch, tgt_len), values in [0, vocab_size)
    ) -> torch.Tensor:              # float32, (batch, tgt_len, vocab_size)
        ...
```

Constructor parameters:

- `vocab_size`: number of entries in the embedding matrix / output vocabulary. Configuration parameter (37000 for En-De, 32000 for En-Fr). No default.
- `d_model`, `h`, `d_k`, `d_v`, `d_ff`, `N`, `dropout`, `max_seq_len`: forwarded to the sub-module constructors with the same defaults as the shared constants.
- `pad_id`: the token ID used for padding. When `None`, no padding masks are constructed (source mask is `None`, target mask is causal-only). When an integer, padding masks are derived by comparing token tensors to this value. See Open Questions regarding a default value.

`forward` inputs:

- `src_tokens`: `int64` tensor of shape `(batch, src_len)`, values in `[0, vocab_size)`.
- `tgt_tokens`: `int64` tensor of shape `(batch, tgt_len)`, values in `[0, vocab_size)`. Conventionally shifted right (begins with a BOS token).

Return:

- `logits`: `float32` tensor of shape `(batch, tgt_len, vocab_size)`. Computed as `decoder_output @ token_embedding.weight.T` with no bias and no embedding scaling applied to the weight.

Semantics: `logits[b, t, v]` is the unnormalized log-probability for vocabulary token `v` at decoder position `t` for batch element `b`. Applying `softmax(logits, dim=-1)` yields a valid probability distribution per position.

The model owns exactly one `TokenEmbedding` instance and one `PositionalEncoding` instance, shared between the source and target sides. The output projection does not create a separate parameter — it reuses `token_embedding.weight` (the raw, unscaled `nn.Parameter` of shape `(vocab_size, d_model)`) via `F.linear(decoder_output, token_embedding.weight)`, which computes `decoder_output @ weight.T`.

## Algorithm

1. In `__init__`, create and store the following sub-modules:
   - `self.token_embedding = TokenEmbedding(vocab_size, d_model)`
   - `self.positional_encoding = PositionalEncoding(d_model, max_seq_len, dropout)`
   - `self.encoder = EncoderStack(N, d_model, h, d_k, d_v, d_ff, dropout)`
   - `self.decoder = DecoderStack(d_model, h, d_k, d_v, d_ff, dropout, N)`
   - Store `self.pad_id = pad_id`.

2. In `forward(self, src_tokens, tgt_tokens)`:

3. Construct `src_mask`:
   - If `self.pad_id is not None`: `src_mask = (src_tokens == self.pad_id).unsqueeze(1).unsqueeze(2)`, producing a `bool` tensor of shape `(batch, 1, 1, src_len)`. This is broadcastable to `(batch, n_heads, src_len, src_len)` for encoder self-attention and `(batch, n_heads, tgt_len, src_len)` for decoder cross-attention.
   - If `self.pad_id is None`: `src_mask = None`.

4. Construct `tgt_mask`:
   - Let `tgt_len = tgt_tokens.size(1)`.
   - Create the causal mask: `causal_mask = torch.triu(torch.ones(tgt_len, tgt_len, dtype=torch.bool, device=tgt_tokens.device), diagonal=1)`. This has `True` at positions `(i, j)` where `j > i` (future positions), shape `(tgt_len, tgt_len)`.
   - If `self.pad_id is not None`: `tgt_pad_mask = (tgt_tokens == self.pad_id).unsqueeze(1).unsqueeze(2)`, shape `(batch, 1, 1, tgt_len)`. Then `tgt_mask = tgt_pad_mask | causal_mask`, broadcasting to shape `(batch, 1, tgt_len, tgt_len)`.
   - If `self.pad_id is None`: `tgt_mask = causal_mask.unsqueeze(0).unsqueeze(0)`, shape `(1, 1, tgt_len, tgt_len)`, broadcastable to `(batch, n_heads, tgt_len, tgt_len)`.

5. Encode the source:
   - `src_emb = self.positional_encoding(self.token_embedding(src_tokens))` — `token_embedding` applies the $\sqrt{d_{\text{model}}}$ scaling internally; `positional_encoding` adds the PE buffer and applies dropout to the sum. Output shape: `(batch, src_len, d_model)`.

6. Run the encoder:
   - `encoder_output = self.encoder(src_emb, src_mask)` — shape `(batch, src_len, d_model)`.

7. Embed the target:
   - `tgt_emb = self.positional_encoding(self.token_embedding(tgt_tokens))` — same shared `token_embedding` and `positional_encoding` instances. Output shape: `(batch, tgt_len, d_model)`.

8. Run the decoder:
   - `decoder_output = self.decoder(tgt_emb, encoder_output, src_mask, tgt_mask)` — shape `(batch, tgt_len, d_model)`.

9. Output projection:
   - `logits = F.linear(decoder_output, self.token_embedding.weight)` — computes `decoder_output @ self.token_embedding.weight.T`. The weight is the raw, unscaled `nn.Parameter` of shape `(vocab_size, d_model)`; no $\sqrt{d_{\text{model}}}$ factor is applied here. Output shape: `(batch, tgt_len, vocab_size)`.

10. Return `logits`.

Shape-tracking table:

| Step | Input shape(s) | Output shape |
|------|----------------|--------------|
| 3 | `src_tokens (batch, src_len)` | `src_mask (batch, 1, 1, src_len)` or `None` |
| 4 | `tgt_tokens (batch, tgt_len)` | `tgt_mask (batch, 1, tgt_len, tgt_len)` or `(1, 1, tgt_len, tgt_len)` |
| 5 | `src_tokens (batch, src_len)` | `src_emb (batch, src_len, d_model)` |
| 6 | `src_emb (batch, src_len, d_model)`, `src_mask` | `encoder_output (batch, src_len, d_model)` |
| 7 | `tgt_tokens (batch, tgt_len)` | `tgt_emb (batch, tgt_len, d_model)` |
| 8 | `tgt_emb (batch, tgt_len, d_model)`, `encoder_output (batch, src_len, d_model)`, `src_mask`, `tgt_mask` | `decoder_output (batch, tgt_len, d_model)` |
| 9 | `decoder_output (batch, tgt_len, d_model)`, `weight (vocab_size, d_model)` | `logits (batch, tgt_len, vocab_size)` |

## Numerical Behavior

All floating-point computation is `float32`. The output projection (`F.linear`) is a standard matrix multiply with no precision concerns beyond standard float32 behavior. No exponentials, large-negative masking constants, or divisions by small numbers are introduced at this level — those are all inside the sub-modules. The `token_embedding.weight` used in the output projection is the unscaled parameter (values on the order of Xavier-initialized weights, roughly $\pm\sqrt{6/(\text{vocab\_size}+d_{\text{model}})}$); no scaling artifact is introduced.

## Edge Cases & Failure Mode Analysis

- `pad_id is None`: `src_mask` is `None` (passed to encoder and decoder as `None`), `tgt_mask` is causal-only with shape `(1, 1, tgt_len, tgt_len)`. Both encoder and decoder stacks accept `None` masks per their interfaces.
- `src_len > max_seq_len` or `tgt_len > max_seq_len`: `positional_encoding` will index beyond its pre-computed buffer. This is an error condition; no clamping is performed.
- Token ID outside `[0, vocab_size)`: `token_embedding` lookup will index out of bounds. No validation is performed; this is the caller's responsibility.
- `tgt_len = 1`: causal mask is a 1×1 all-False tensor (no future positions to mask). The model must still produce valid output of shape `(batch, 1, vocab_size)`.
- All tokens in a batch element are padding: the corresponding rows of `src_mask` / `tgt_pad_mask` are all `True`. Attention scores for those positions are fully masked; this does not crash but may produce `NaN` from softmax over an all-masked row if not handled inside `scaled_dot_product_attention`. That handling is out of scope for this task.
- `batch = 1`: all mask broadcasting works identically; no special handling needed.

Most dangerous failure mode: the causal mask orientation being inverted. If the coder uses `torch.tril` (keeping lower triangle as `True`) instead of `torch.triu(..., diagonal=1)` (setting upper triangle as `True` = mask out), the mask convention is inverted: the decoder attends to future positions and is blocked from attending to past positions. This produces plausible-looking logits that train poorly or not at all, without any crash or shape error. A test must verify that the decoder output for position $t$ does not depend on `tgt_tokens` at any position $t' > t$ (feed two inputs that differ only at a future position and check that logits at earlier positions are identical). A secondary check: verify that logits at position $t$ do change when `tgt_tokens` at position $t' \le t$ changes.

## Acceptance Criteria

1. **Output shape**: Given `src_tokens` of shape `(2, 10)` and `tgt_tokens` of shape `(2, 8)` with `vocab_size=100`, `d_model=64`, `N=2`, `h=4`, `d_k=32`, `d_v=32`, `d_ff=128` (small config for test speed), the returned `logits` has shape `(2, 8, 100)` and dtype `float32`.

2. **Output projection uses shared unscaled weight**: Verify that `F.linear(decoder_output, model.token_embedding.weight)` equals the model's `forward` output when `decoder_output` is obtained by manually running the decoder with the same inputs. Equivalently, verify that modifying `model.token_embedding.weight` (e.g., scaling it by 2) changes `logits` proportionally, confirming the output projection reads from the same parameter object. Additionally verify that the projection does not apply $\sqrt{d_{\text{model}}}$ scaling: construct a `TokenEmbedding` with known weights, feed a decoder output of all ones, and check `logits == weight` (not `weight * sqrt(d_model)`).

3. **Softmax yields valid distribution**: Apply `torch.softmax(logits, dim=-1)` to the output; verify each row sums to 1.0 within tolerance `1e-5` and all values are in `[0, 1]`.

4. **Causal masking**: With `pad_id=None` (no padding mask), feed two `tgt_tokens` tensors that are identical in positions `0..t` but differ at position `t+1`. Verify that `logits[:, :t+1, :]` is identical (within `atol=1e-6`) between the two runs, confirming the causal mask prevents future information leakage. Conversely, feed two tensors identical at position `t+1` but differing at position `t`; verify `logits[:, t+1, :]` differs, confirming past positions are visible.

5. **Padding mask for source**: With `pad_id` set to a specific value (e.g., `0`), construct `src_tokens` where one batch element has padding at the end. Verify that changing the non-padding source tokens changes `logits`, but changing only the padding positions (values at indices where `src_tokens == pad_id`) does not change `logits` (within `atol=1e-6`).

6. **Shared embedding and PE instances**: Verify that `model.token_embedding` is the same object used for both source and target embedding (i.e., only one `TokenEmbedding` instance exists). Verify the same for `model.positional_encoding`. Check via identity: `id(model.token_embedding)` is a single object, and modifying its weight affects both source and target paths.

7. **Mask shapes are broadcastable**: Verify that `src_mask` (when `pad_id` is not `None`) has shape `(batch, 1, 1, src_len)` and `tgt_mask` has shape `(batch, 1, tgt_len, tgt_len)`. When `pad_id` is `None`, verify `src_mask` is `None` and `tgt_mask` has shape `(1, 1, tgt_len, tgt_len)`.

## Out of Scope

- Internal implementation of `EncoderStack`, `DecoderStack`, `TokenEmbedding`, `PositionalEncoding` — these are dependency tasks with fixed interfaces.
- Checkpoint averaging — a model-loading concern handled outside the forward pass.
- Beam search, label smoothing, and learning rate scheduling — downstream utility tasks.
- Handling of all-masked attention rows (producing `NaN` from softmax) — this is inside `scaled_dot_product_attention`.
- Validation of token ID ranges — caller's responsibility.
- BOS/EOS token management — the caller provides already-shifted `tgt_tokens`.

## Open Questions

- **`pad_id` default value**: The design specifies that padding masks are created but does not state the pad token ID. Different tokenizers use different values (commonly 0, 1, or 2). The spec makes `pad_id` a constructor parameter defaulting to `None` (no padding mask). If a specific default is required for WMT En-De or En-Fr, it should be provided by the caller or fixed by the design.