# Task: learning_rate_scheduler

## Purpose
Computes the learning rate for a given training step using the Transformer's warmup-based schedule. Used to configure a `LambdaLR` scheduler for the Adam optimizer during training.

## Interface
```python
def learning_rate_lambda(step: int, d_model: int = 512, warmup: int = 4000) -> float
```

Parameters:
- `step`: current training step number, 1-indexed. Must be a positive integer (>= 1).
- `d_model`: model dimension, default 512.
- `warmup`: warmup step count, default 4000.

Returns:
- A `float` (Python float, which will be cast to `float32` when used by a scheduler) equal to $d_{\text{model}}^{-0.5} \cdot \min(step^{-0.5}, step \cdot warmup^{-1.5})$.

This is a pure function of `step` with fixed constants; it has no learnable state and owns no `nn.Module` parameters. It is intended to be passed as the `lr_lambda` to `torch.optim.lr_scheduler.LambdaLR`, meaning the returned value is the multiplicative factor applied to the optimizer's base learning rate of 1.0.

## Algorithm
1. Assert or otherwise ensure `step >= 1`. (The caller is responsible for not passing 0; behavior at step 0 is not defined by the formula since $0^{-0.5}$ is undefined.)
2. Compute `arg1 = step ** (-0.5)`.
3. Compute `arg2 = step * (warmup ** (-1.5))`.
4. Compute `lr = (d_model ** (-0.5)) * min(arg1, arg2)`.
5. Return `lr` as a Python float.

Shape-tracking table: not applicable (scalar-only computation, no tensor operations).

## Numerical Behavior
All computation is scalar floating-point. Use Python `float` (double precision) for the computation and return it; the consumer (`LambdaLR`) will handle `float32` context. The terms `warmup ** (-1.5)` and `d_model ** (-0.5)` are constants and can be precomputed. At the warmup boundary (`step == warmup`), `arg1 == arg2` exactly in real arithmetic; in floating-point they may differ by one ULP, but `min` selects the smaller, which is acceptable. No large-magnitude sums or exponentials are involved; the only division is by `step` (>= 1) and by constants, so no division-by-small-number risk.

## Edge Cases & Failure Mode Analysis
- `step == 1`: must return $512^{-0.5} \cdot 1 \cdot 4000^{-1.5}$ (the warmup-linear branch is smaller).
- `step == warmup == 4000`: both branches equal; result is $512^{-0.5} \cdot 4000^{-0.5}$.
- `step > warmup`: the inverse-sqrt branch (`step ** -0.5`) is smaller; rate decreases as `step` increases.
- `step == 0`: undefined by the formula; this function does not need to handle it (caller must ensure 1-indexed steps).
- `d_model` or `warmup` overridden: formula must use the provided values, not hardcoded 512/4000.

Most dangerous failure Mode: Using 0-indexed steps (passing `step` starting from 0) silently shifts the entire schedule and produces a division-by-zero or an undefined/inf value at the first step, which may be masked by downstream handling. A test must verify the exact value at `step=1` (1-indexed), not just that the function returns a finite positive number.

## Acceptance Criteria
- With default `d_model=512`, `warmup=4000`:
  - At `step=1`, the returned value equals $512^{-0.5} \cdot 1 \cdot 4000^{-1.5}$ to within a relative tolerance of `1e-6`.
  - At `step=4000`, the returned value equals $512^{-0.5} \cdot 4000^{-0.5}$ to within a relative tolerance of `1e-6`.
  - At `step=8000`, the returned value is strictly less than the value at `step=4000`.
  - For `step` in the warmup phase (e.g. `step=2000`), the returned value equals $512^{-0.5} \cdot 2000 \cdot 4000^{-1.5}$ (linear branch is active), to within relative tolerance `1e-6`.
  - For `step` past warmup (e.g. `step=16000`), the returned value equals $512^{-0.5} \cdot 16000^{-0.5}$ (inverse-sqrt branch active), to within relative tolerance `1e-6`.
  - The returned value is monotonically increasing on `step` in `[1, 4000]` and monotonically decreasing on `step` in `[4000, 16000]`.
- With `d_model=1024`, `warmup=8000`: at `step=8000`, the returned value equals $1024^{-0.5} \cdot 8000^{-0.5}$ to within relative tolerance `1e-6` (confirms constants are not hardcoded).

## Out of Scope
- Constructing the `torch.optim.Adam` optimizer or its `betas`/`eps` settings ($\beta_1=0.9, \beta_2=0.98, \epsilon=10^{-9}$); that is the caller's responsibility.
- Constructing the `LambdaLR` scheduler instance; this task provides the lambda function only.
- Checkpoint averaging or any inference-time learning-rate handling.
- Handling `step=0` or 0-indexed step counting.

## Open Questions
None.