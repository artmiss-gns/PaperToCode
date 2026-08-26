# Task: label_smoothing_loss

## Purpose
Computes cross-entropy loss with label smoothing ($\epsilon_{ls}=0.1$) over model logits and target token IDs. This is the training-time loss function consumed by the training loop; it sits downstream of `transformer_model` output and is not part of the model assembly chain.

## Interface

```python
class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size: int, eps: float = 0.1, padding_idx: Optional[int] = None):
        ...

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        ...
```

Parameters:
- `vocab_size` (`int`): size of the output vocabulary. Must equal `logits.shape[-1]`.
- `eps` (`float`, default `0.1`): label smoothing parameter $\epsilon_{ls}$.
- `padding_idx` (`Optional[int]`, default `None`): token ID representing padding. When not `None`, positions where `targets == padding_idx` are excluded from the loss average. When `None`, all positions contribute equally.

Inputs to `forward`:
- `logits`: `float32` tensor of shape `(batch, seq_len, vocab_size)` — unnormalized log-probabilities from the model.
- `targets`: `int64` tensor of shape `(batch, seq_len)` — ground-truth token IDs, values in `[0, vocab_size)`.

Returns:
- `loss`: `float32` scalar tensor — the label-smoothed cross-entropy averaged over all contributing positions (all positions if `padding_idx is None`, otherwise non-padding positions only). The returned tensor is part of the autograd graph and supports `backward()`.

## Algorithm

1. Compute log-probabilities: `log_probs = F.log_softmax(logits, dim=-1)`, yielding a `float32` tensor of shape `(batch, seq_len, vocab_size)`.

2. Gather the log-probability of the correct class at each position. Reshape `targets` to `(batch, seq_len, 1)` and use it as an index along the last dimension of `log_probs`, producing `log_p_correct` of shape `(batch, seq_len)`.

3. Compute the uniform-smoothing component: `uniform_log_prob = log_probs.mean(dim=-1)`, yielding a `float32` tensor of shape `(batch, seq_len)`. This equals $\frac{1}{K}\sum_{j=1}^{K} \log p_j$.

4. Compute the per-position loss:
$$\text{loss\_per\_pos} = -0.9 \cdot \text{log\_p\_correct} - 0.1 \cdot \text{uniform\_log\_prob}$$
   This expands to $-\left(0.9 + \frac{0.1}{K}\right)\log p_k - \sum_{j \neq k}\frac{0.1}{K}\log p_j$, matching the required formula.

5. If `padding_idx is not None`, construct a boolean mask `non_pad = (targets != padding_idx)` of shape `(batch, seq_len)`. Zero out `loss_per_pos` at padding positions, then divide the sum by the number of non-padding positions (`non_pad.sum()`) to get the mean. If the count of non-padding positions is zero, return `loss_per_pos.sum() * 0.0` (a zero-valued scalar that remains in the autograd graph).

6. If `padding_idx is None`, return `loss_per_pos.mean()`.

## Numerical Behavior

All computation is in `float32`. `F.log_softmax` is numerically stable (it computes log-sum-exp internally, avoiding direct computation of `log(softmax(x))`). No additional precision-sensitive operations arise: the coefficients `0.9` and `0.1` are well-scaled, and no division by small numbers occurs beyond the mean over non-padding positions (guarded against zero in step 5).

## Edge Cases & Failure Mode Analysis

- All-padding batch: if every position is a padding token and `padding_idx is not None`, the non-padding count is zero. Must return a zero scalar that retains gradient connectivity (not `torch.tensor(0.0)` which would break autograd).
- `vocab_size` mismatch: if `logits.shape[-1] != vocab_size`, the behavior is undefined — no runtime check is required by this spec, but the caller must ensure consistency.
- Single-position input: `batch=1, seq_len=1` must produce a valid scalar loss.
- `targets` containing `padding_idx` when `padding_idx is None`: padding tokens are treated as ordinary targets and contribute to the loss. This is the caller's responsibility.

Most dangerous failure mode: Using `F.kl_div` instead of direct cross-entropy. `F.kl_div(input, target)` computes $\sum q \log(q/p) = \sum q \log q - \sum q \log p$, which differs from the required cross-entropy $-\sum q \log p$ by the constant entropy term $\sum q \log q$. This constant does not affect gradients but shifts the absolute loss value, causing the Required Check (exact formula match) to fail. A test must verify the absolute loss value against an independent manual computation of $-\sum_j q_j \log p_j$, not just gradient behavior or relative ordering.

## Acceptance Criteria

1. Single-position correctness: construct `logits` of shape `(1, 1, K)` with `K=5` where the correct class has a high logit and others are low. Compute `loss` and verify it equals $-[(0.9 + 0.1/K)\log p_k + \sum_{j \neq k}(0.1/K)\log p_j]$ where $p = \text{softmax}(\text{logits})$, computed independently via `torch.softmax` and `torch.log`, to within relative tolerance `1e-5`.

2. Ordering property: for a single position with `K=5` and the same `targets`, logits that assign higher probability to the correct class produce a lower loss than logits that assign higher probability to an incorrect class. Verify `loss_correct < loss_incorrect`.

3. Gradient connectivity: `loss.backward()` on the single-position case produces non-`None` gradients on `logits`. Construct `logits` with `requires_grad=True`.

4. Padding exclusion: construct `logits` of shape `(2, 4, 5)` and `targets` of shape `(2, 4)` where some positions equal `padding_idx=0`. With `padding_idx=0`, verify that the loss equals the mean of `loss_per_pos` over only the non-padding positions, computed independently. Compare to the `padding_idx=None` loss on the same input to confirm they differ.

5. All-padding guard: construct an input where every `targets` entry equals `padding_idx`. Verify the returned loss is `0.0` (scalar) and `loss.backward()` does not raise an error when `logits` has `requires_grad=True`.

6. Shape invariance: verify the output is a scalar (zero-dimensional tensor) for inputs of shape `(3, 10, 100)`.

## Out of Scope
- Computing or applying gradients (handled by the training loop / optimizer).
- Determining which token ID is the padding token (caller's responsibility; passed as `padding_idx`).
- Any model architecture components — this task only consumes model output.
- Reduction over the batch dimension specifically as a separate axis; the loss is a single mean over all contributing positions regardless of batch/sequence structure.

## Open Questions
- The paper does not explicitly mention padding masks for loss computation. The `padding_idx` parameter is included based on standard NMT practice, but whether the paper's training setup actually uses padding (and thus whether this parameter is ever set to non-`None`) is not confirmed by the paper text. The interface supports both modes.