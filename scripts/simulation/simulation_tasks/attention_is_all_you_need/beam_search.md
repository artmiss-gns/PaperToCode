# Task: beam_search

## Purpose

Performs beam search decoding over a trained `TransformerModel` to produce the highest-scoring target translation for each source sentence. This is an inference-only routine: it consumes the model's logits auto-regressively and returns token ID sequences.

## Interface

```python
def beam_search(
    src_tokens: torch.Tensor,
    model: TransformerModel,
    bos_id: int,
    eos_id: int,
    max_len: Optional[int] = None,
    beam_size: int = 4,
    length_penalty_alpha: float = 0.6,
) -> torch.Tensor:
```

Parameters:

- `src_tokens`: `int64` tensor of shape `(batch, src_len)`. Source token IDs. Values in `[0, vocab_size)`.
- `model`: a `TransformerModel` instance. Must expose `.token_embedding`, `.positional_encoding`, `.encoder`, `.decoder`, `.pad_id` as specified by the `transformer_model` task. The model may be checkpoint-averaged; that averaging is performed by the caller before passing the model.
- `bos_id`: `int`. The vocabulary ID of the beginning-of-sequence token used to seed every beam.
- `eos_id`: `int`. The vocabulary ID of the end-of-sequence token. A beam that emits this token is considered finished.
- `max_len`: `int` or `None`. Maximum number of generated tokens (excluding BOS) per source sentence. When `None`, defaults to `src_len + 50` for each example independently (where `src_len` is that example's source length).
- `beam_size`: `int`, default `4`. Number of beams maintained in parallel.
- `length_penalty_alpha`: `float`, default `0.6`. Exponent in the length penalty formula.

Return:

- `output_tokens`: `int64` tensor of shape `(batch, out_len)`. Each row is the best translation for that source sentence (highest length-penalized beam score). The output excludes the BOS token and includes the EOS token if one was generated. Rows shorter than `out_len` are right-padded. Padding value is `model.pad_id` if `model.pad_id is not None`, otherwise `0`. `out_len` equals the maximum output sequence length across the batch; every row's non-padding prefix has length at most `max_len` (or `src_len + 50` if `max_len` is `None`).

Semantics: `output_tokens[b]` is the token sequence that maximizes $\frac{\log P(Y|X)}{lp(|Y|)}$ among all explored beams, where $lp(|Y|) = \frac{(5+|Y|)^\alpha}{(5+1)^\alpha}$ and $|Y|$ is the output length (generated tokens excluding BOS, including EOS if present).

## Algorithm

1. Call `model.eval()` to disable dropout.
2. Let `batch_size = src_tokens.size(0)`, `device = src_tokens.device`. Initialize `results = []`.
2a. If `batch_size == 0`, return `torch.empty((0, 0), dtype=torch.int64, device=device)`.
3. Wrap all subsequent computation in `torch.no_grad()`.
4. For each batch element `b` in `range(batch_size)`:

5. Extract `src = src_tokens[b:b+1]`, shape `(1, src_len)`. Let `src_len = src.size(1)`.
6. Compute `local_max_len = max_len if max_len is not None else src_len + 50`.
7. Construct `src_mask`:
   - If `model.pad_id is not None`: `src_mask = (src == model.pad_id).unsqueeze(1).unsqueeze(2)`, shape `(1, 1, 1, src_len)`, dtype `bool`. This broadcasts to `(beam_size, n_heads, *, src_len)` in both encoder self-attention and decoder cross-attention.
   - If `model.pad_id is None`: `src_mask = None`.
8. Encode the source once:
   - `src_emb = model.positional_encoding(model.token_embedding(src))`, shape `(1, src_len, d_model)`.
   - `enc_output = model.encoder(src_emb, src_mask)`, shape `(1, src_len, d_model)`.
   - `enc_output_beam = enc_output.expand(beam_size, -1, -1)`, shape `(beam_size, src_len, d_model)`. This is a view; the decoder does not modify it in-place.
9. Initialize beams:
   - `sequences = torch.full((beam_size, 1), bos_id, dtype=torch.int64, device=device)`, shape `(beam_size, 1)`.
   - `scores = torch.full((beam_size,), float('-inf'), dtype=torch.float32, device=device)`, then `scores[0] = 0.0`. Only the first beam is active initially; the rest have $-\infty$ score so they will not contribute candidates until the first expansion.
   - `finished = []` — a Python list of `(penalized_score: float, sequence: Tensor)` tuples for beams that have emitted EOS.
10. For `step` in `range(1, local_max_len + 1)`:

11. Let `seq_len = sequences.size(1)` (equals `step` since the sequence started at length 1 and grows by 1 each iteration).
12. Embed the target: `tgt_emb = model.positional_encoding(model.token_embedding(sequences))`, shape `(beam_size, seq_len, d_model)`.
13. Construct the causal target mask:
    - `causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)`, shape `(seq_len, seq_len)`. Entry `(i, j)` is `True` when `j > i`.
    - `tgt_mask = causal_mask.unsqueeze(0).unsqueeze(0)`, shape `(1, 1, seq_len, seq_len)`, broadcastable to `(beam_size, n_heads, seq_len, seq_len)`.
    - No target padding mask is added: beam search sequences contain only generated tokens (no `pad_id`), so there are no target positions to mask beyond the causal constraint.
14. Run the decoder: `dec_output = model.decoder(tgt_emb, enc_output_beam, src_mask, tgt_mask)`, shape `(beam_size, seq_len, d_model)`.
15. Compute logits: `logits = F.linear(dec_output, model.token_embedding.weight)`, shape `(beam_size, seq_len, vocab_size)`. This reuses the shared embedding weight (shape `(vocab_size, d_model)`) as the output projection, with no scaling.
16. Extract last-position log-probabilities: `log_probs = F.log_softmax(logits[:, -1, :], dim=-1)`, shape `(beam_size, vocab_size)`.
17. Compute candidate scores: `candidate_scores = scores.unsqueeze(1) + log_probs`, shape `(beam_size, vocab_size)`. For finished beams (score $= -\infty$), this yields $-\infty$ for all candidates, preventing them from being selected.
18. Flatten: `flat_scores = candidate_scores.view(-1)`, shape `(beam_size * vocab_size,)`.
19. Select top-`beam_size`: `top_scores, top_indices = flat_scores.topk(beam_size)`, both shape `(beam_size,)`.
20. Decode indices:
    - `vocab_size = log_probs.size(-1)`
    - `beam_indices = top_indices // vocab_size`, shape `(beam_size,)` — index of the parent beam.
    - `token_indices = top_indices % vocab_size`, shape `(beam_size,)` — the new token ID.
21. Update sequences: `sequences = torch.cat([sequences[beam_indices], token_indices.unsqueeze(1)], dim=1)`, shape `(beam_size, seq_len + 1)`.
22. Update scores: `scores = top_scores`, shape `(beam_size,)`.
23. Check for finished beams: for each `i` in `range(beam_size)`:
    - If `token_indices[i].item() == eos_id`:
      - Compute output length: `out_len = sequences.size(1) - 1` (number of generated tokens excluding BOS, including this EOS).
      - Compute length penalty: $lp = \frac{(5 + \text{out\_len})^{\alpha}}{(5 + 1)^{\alpha}}$.
      - Compute penalized score: `penalized_score = scores[i].item() / lp`.
      - Append `(penalized_score, sequences[i].clone())` to `finished`.
      - Set `scores[i] = float('-inf')` so this beam will not be expanded further.
24. Check termination: if `bool(torch.isinf(scores).all())` is `True` (all beams finished), break out of the step loop.
25. After the step loop (either by termination or reaching `local_max_len`):
    - If `finished` is non-empty: select `best_seq = max(finished, key=lambda x: x[0])[1]` — the finished sequence with the highest penalized score.
    - If `finished` is empty (no beam emitted EOS): for each beam `i` with `scores[i]` not $-\infty$, compute `out_len = sequences.size(1) - 1`, $lp = \frac{(5+\text{out\_len})^\alpha}{(5+1)^\alpha}$, `penalized = scores[i].item() / lp`, and select the beam with the highest `penalized`. If all scores are $-\infty$ (degenerate case), fall back to `sequences[0]`.
26. Strip BOS: `best_seq = best_seq[1:]`.
27. Append `best_seq` to `results`.

28. After processing all batch elements, pad to a rectangular tensor:
    - `max_out_len = max(r.size(0) for r in results)`.
    - `pad_value = model.pad_id if model.pad_id is not None else 0`.
    - `output = torch.full((batch_size, max_out_len), pad_value, dtype=torch.int64, device=device)`.
    - For each `b`, `r` in `enumerate(results)`: `output[b, :r.size(0)] = r`.
29. Return `output`.

Shape-tracking table:

| Step | Input shape(s) | Output shape |
|------|----------------|--------------|
| 5 | `src_tokens (batch, src_len)` | `src (1, src_len)` |
| 7 | `src (1, src_len)` | `src_mask (1, 1, 1, src_len)` or `None` |
| 8 | `src (1, src_len)` | `src_emb (1, src_len, d_model)` |
| 8 | `src_emb (1, src_len, d_model)`, `src_mask` | `enc_output (1, src_len, d_model)` |
| 8 | `enc_output (1, src_len, d_model)` | `enc_output_beam (beam_size, src_len, d_model)` |
| 9 | — | `sequences (beam_size, 1)`, `scores (beam_size,)` |
| 12 | `sequences (beam_size, seq_len)` | `tgt_emb (beam_size, seq_len, d_model)` |
| 13 | `seq_len` (scalar) | `tgt_mask (1, 1, seq_len, seq_len)` |
| 14 | `tgt_emb (beam_size, seq_len, d_model)`, `enc_output_beam (beam_size, src_len, d_model)`, `src_mask`, `tgt_mask` | `dec_output (beam_size, seq_len, d_model)` |
| 15 | `dec_output (beam_size, seq_len, d_model)`, `weight (vocab_size, d_model)` | `logits (beam_size, seq_len, vocab_size)` |
| 16 | `logits (beam_size, seq_len, vocab_size)` | `log_probs (beam_size, vocab_size)` |
| 17 | `scores (beam_size,)`, `log_probs (beam_size, vocab_size)` | `candidate_scores (beam_size, vocab_size)` |
| 18 | `candidate_scores (beam_size, vocab_size)` | `flat_scores (beam_size * vocab_size,)` |
| 19 | `flat_scores (beam_size * vocab_size,)` | `top_scores (beam_size,)`, `top_indices (beam_size,)` |
| 21 | `sequences (beam_size, seq_len)`, `beam_indices (beam_size,)`, `token_indices (beam_size,)` | `new_sequences (beam_size, seq_len + 1)` |
| 28 | `results (list of 1D tensors)` | `output (batch, max_out_len)` |

## Numerical Behavior

All floating-point computation is `float32`. Precision-sensitive steps:

- `F.log_softmax` at step 16: PyTorch's implementation subtracts the max before exponentiation, which is numerically stable. No additional handling needed.
- Accumulated `scores` are sums of log-probabilities across steps. For long sequences (up to `src_len + 50` ≈ 5050 steps), these can reach magnitudes of several thousand (negative). This is well within `float32` range.
- The length penalty $lp = \frac{(5+|Y|)^\alpha}{(5+1)^\alpha}$ with $\alpha=0.6$ and $|Y|$ up to ~5050: $(5+5050)^{0.6} \approx 263$, so $lp \approx 263 / 6^{0.6} \approx 263 / 2.93 \approx 90$. The division `scores[i] / lp` is safe; $lp$ is always $\geq 1$ for $|Y| \geq 1$.
- $-\infty$ score propagation: `float('-inf') + finite = -inf` and `float('-inf') + float('-inf') = -inf` in PyTorch. `topk` ranks $-\infty$ lowest. No NaN is produced as long as `log_probs` contains no NaN (guaranteed by `log_softmax` on finite `logits`).

## Edge Cases & Failure Mode Analysis

- `batch_size = 0`: `results` is empty; `max()` on an empty list raises `ValueError`. The function should return an empty tensor of shape `(0, 0)` with dtype `int64` without entering the per-element loop. Add an early return: if `batch_size == 0`, return `torch.empty((0, 0), dtype=torch.int64, device=device)`.
- `src_len = 0` for an example: `local_max_len = 50`. The encoder processes a zero-length source. The model's encoder and decoder must handle `seq_len = 0` without crashing. If they cannot, this is an upstream limitation.
- `beam_size = 1`: reduces to greedy decoding. The algorithm must still work: only the first beam is active, and each step selects the single highest-scoring token.
- `beam_size > vocab_size`: `flat_scores` has fewer than `beam_size` finite entries. `topk` would select $-\infty$ entries with arbitrary indices. The resulting beams have $-\infty$ scores and are never selected as best. The output is still correct but the algorithm does extra work. This is unlikely in practice (vocab_size ≥ 32000, beam_size = 4).
- All beams finish before `local_max_len`: the loop breaks early at step 24. The best finished beam is selected. Correct.
- No beam finishes before `local_max_len`: the loop runs to completion. The best active beam (by penalized score) is selected. Its output does not include EOS.
- `model.pad_id is None`: `src_mask` is `None`; no padding mask is applied. Output is padded with `0`.
- `max_len = 0`: the step loop does not execute. `finished` is empty. The best active beam is `[BOS]`; after stripping BOS, the result is an empty 1D tensor. This is a valid (if degenerate) output.
- `eos_id` appears in the source tokens: this does not affect beam search; EOS is only checked in the decoder output, not the source.
- A beam emits `eos_id` at step 1: `out_len = 1`, the output is `[eos_id]` after stripping BOS.

Most dangerous failure mode: forgetting to set `scores[i] = float('-inf')` after a beam emits EOS (step 23). Without this, the finished beam continues to be expanded in subsequent steps. Its children would have sequences like `[BOS, ..., EOS, t_next, ...]` — valid-looking token sequences with tokens after EOS. The output would be structurally correct (right shape, right dtype) but semantically wrong: it would contain a spurious continuation past the EOS token, and the length penalty would be computed on the wrong sequence length. A test must verify that no output row contains any non-padding token at or after the first `eos_id` position. Specifically: for each output row, find the index of the first `eos_id`; if found, every token at a higher index must equal the padding value.

## Acceptance Criteria

1. **Output dtype and dimensionality**: Call `beam_search` with `src_tokens` of shape `(2, 10)`, a `TransformerModel` with `vocab_size=100`, `bos_id=1`, `eos_id=2`, `beam_size=4`, `max_len=None`. Verify the return is a `torch.Tensor` with `dtype=torch.int64` and `dim() == 2`.

2. **Output batch dimension**: With `batch_size=3`, verify `output.size(0) == 3`.

3. **Output length constraint**: With `src_tokens` of shape `(1, 10)` and `max_len=None`, verify `output.size(1) <= 60` (i.e., `src_len + 50`). With `max_len=15` explicitly, verify `output.size(1) <= 15`.

4. **Model eval mode**: After calling `beam_search`, verify `model.training == False`.

5. **No gradient tracking**: Verify that none of the intermediate computations require gradients. After the call, verify no new entries in `torch.autograd.grad_mode` are active (equivalently, wrap the call in `torch.no_grad()` and verify no error; or check that `output.requires_grad == False`).

6. **Greedy equivalence (beam_size=1)**: Construct a small `TransformerModel` (e.g., `vocab_size=50`, `d_model=32`, `h=4`, `d_k=8`, `d_v=8`, `d_ff=64`, `N=2`). Call `beam_search` with `beam_size=1`. Independently implement greedy decoding: start with `[bos_id]`, at each step call `model(src, tgt)` and append `argmax(logits[:, -1, :])` until `eos_id` or `max_len`. Verify the beam_search output matches the greedy output exactly (up to padding).

7. **EOS terminates expansion**: Run `beam_search` with `beam_size=4` on a model trained or constructed to emit `eos_id` early. For each output row, find the index of the first occurrence of `eos_id`. Verify that every token at a higher index equals the padding value (`model.pad_id` if not `None`, else `0`). This must be checked even when the output is shorter than `max_len`.

8. **Length penalty affects selection**: Construct two scenarios with the same model and source but different `length_penalty_alpha` values (e.g., `0.0` vs `0.6`). With `alpha=0.0`, length penalty is always 1.0 (no penalty). Verify that the outputs can differ, confirming the length penalty is applied. If the outputs happen to be identical for a particular model, use a model where beams of different lengths have comparable raw scores.

9. **BOS excluded from output**: Verify that `output[b, 0] != bos_id` for all `b` (unless the first generated token happens to equal `bos_id`, which is unlikely but not impossible; to make this test deterministic, use a model where the first generated token is known).

10. **All rows padded to same length**: Verify `output.size(1)` equals the maximum non-padded length across all rows. For each row, the non-padded prefix (tokens not equal to the padding value) should have length at most `local_max_len`.

## Out of Scope

- Checkpoint averaging: the caller is responsible for averaging model parameters before passing the model to `beam_search`. This function does not load, average, or modify checkpoints.
- Training: this function is inference-only. It does not compute loss, backpropagate, or update model parameters.
- Batched beam search vectorization across the batch dimension: this function processes each batch element sequentially in a Python loop. Vectorizing across the batch dimension (with potentially different beam states per example) is not required.
- KV caching in the decoder: the decoder is called with the full target sequence at each step. Incremental decoding with cached keys/values is not implemented.
- The internal implementations of `TokenEmbedding`, `PositionalEncoding`, `EncoderStack`, and `DecoderStack`: this function calls them as black boxes via the `model`'s attributes, following the call patterns shown in the `transformer_model` task's algorithm.

## Open Questions

1. The task description's input list does not include `bos_id` and `eos_id`, but these are essential for beam search (seeding beams and detecting termination). This spec adds them as required parameters. Should they instead be retrieved from the model (e.g., `model.bos_id`, `model.eos_id`)? The `transformer_model` interface does not define these attributes.

2. The task notes state "tgt_mask can be constructed as all-attend (no future positions exist yet)" during auto-regressive decoding. This spec uses a causal mask instead, because the `TransformerModel` has N=6 decoder layers and was trained with a causal mask. In a multi-layer decoder, using all-attend at inference changes the representations at earlier positions in layer $k > 1$ (because their keys in layer $k-1$ would include future positions), which changes the output at the last position. A causal mask is required to match training behavior. Should the all-attend approach be used despite this discrepancy?

3. The output padding value when `model.pad_id is None` is set to `0` in this spec. If `0` is a valid vocabulary token, this makes padding indistinguishable from a real token. Should a dedicated padding value be used, or should the function require `model.pad_id is not None`?

4. Whether the output should include the EOS token is not specified by the task description. This spec includes it (the sequence is truncated at the first EOS, and EOS is the last non-padding token in the row). If EOS should be excluded, step 26 would additionally truncate the sequence before the EOS token.