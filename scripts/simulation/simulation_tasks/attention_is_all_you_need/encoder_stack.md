# Task: encoder_stack

## Purpose
A stack of $N=6$ identical `EncoderLayer` instances applied sequentially. Consumes the embedded + positionally-encoded source sequence and produces the encoder representation $\mathbf{z}$ consumed by the decoder cross-attention.

## Interface

```python
class EncoderStack(nn.Module):
    def __init__(
        self,
        N: int = 6,
        d_model: int = 512,
        h: int = 8,
        d_k: int = 64,
        d_v: int = 64,
        d_ff: int = 2048,
        dropout: float = 0.1,
    ):
        ...

    def forward(
        self,
        x: torch.Tensor,          # float32, (batch, seq_len, d_model)
        src_mask: Optional[torch.Tensor] = None,  # bool, broadcastable to (batch, n_heads, seq_len, seq_len); True = mask out
    ) -> torch.Tensor:
        ...
```

`__init__` parameters:

- `N`: number of encoder layers, default `6`.
- `d_model`, `h`, `d_k`, `d_v`, `d_ff`, `dropout`: forwarded unchanged to every `EncoderLayer` constructor. Defaults match the shared constants ($d_{\text{model}}=512$, $h=8$, $d_k=d_v=64$, $d_ff=2048$, $P_{\text{drop}}=0.1$).

`forward` inputs:

- `x`: `float32` tensor of shape `(batch, seq_len, d_model)` — sum of source token embedding and positional encoding.
- `src_mask`: `bool` tensor broadcastable to `(batch, n_heads, seq_len, seq_len)` or `None`. `True` = mask out. Identical reference passed to every layer; no per-layer transformation.

Return:

- `output`: `float32` tensor of shape `(batch, seq_len, d_model)` — encoder representation $\mathbf{z}$.

## Algorithm

1. In `__init__`, construct `N` independent `EncoderLayer` instances, each with the same constructor arguments (`d_model`, `h`, `d_k`, `d_v`, `d_ff`, `dropout`). Store them as an `nn.ModuleList` so PyTorch registers all parameters. Each layer owns its own parameters; no sharing across layers.
2. In `forward`, iterate over the `ModuleList` in order. For each layer, call `output = layer(output, src_mask)` where `output` is initialized to `x` and updated each iteration. The same `src_mask` tensor reference is passed to every layer unchanged.
3. Return the final `output`.

Shape-tracking table:

| Step | Input shape(s) | Output shape |
|------|----------------|--------------|
| 2 (per layer) | `x (batch, seq_len, d_model)`, `src_mask` | `(batch, seq_len, d_model)` |

## Numerical Behavior

All computation is `float32`. No precision-sensitive operations are introduced in this task; every numerical concern is inside `EncoderLayer` and its submodules.

## Edge Cases & Failure Mode Analysis

- `src_mask` is `None`: forward must pass `None` to each layer; layers then run unmasked attention.
- `seq_len` varies between calls: the stack has no sequence-length-dependent state; each call processes whatever `seq_len` is given.
- `N=0`: the stack returns `x` unchanged. No crash, no layer application.

Most dangerous failure mode: storing the layers in a plain Python `list` instead of `nn.ModuleList`. The forward pass still runs and produces correct output, but the parameters of all 6 layers are invisible to `model.parameters()`, `state_dict()`, and the optimizer. Training proceeds silently with uninitialized / unupdated layer parameters. A test must verify that the number of registered parameter tensors equals the expected count for 6 independent `EncoderLayer` instances (not zero), and that gradients flow to layers beyond the first.

## Acceptance Criteria

- Output shape: given `x` of shape `(batch, seq_len, 512)` and any valid `src_mask`, `forward` returns a `float32` tensor of shape `(batch, seq_len, 512)`.
- Exactly 6 layers: the internal `ModuleList` (or equivalent registered submodule container) has length 6, and each element is an `EncoderLayer` instance. A forward hook or call counter on the contained layers must record exactly 6 invocations per `forward` call.
- Same mask to every layer: when a non-`None` `src_mask` is provided, all 6 layers receive the identical tensor object (identity check) or an equivalent tensor (broadcast-equality check). Verify by mocking or hooking `EncoderLayer.forward` to capture the `src_mask` argument at each of the 6 calls and asserting all 6 are `True`-equal to the input `src_mask`.
- Sequential composition: construct an `EncoderStack` with `N=2`, replace the two layers with deterministic identity-like stubs that add a known constant, and verify the output equals `x + constant_layer1 + constant_layer2` (order-dependent, layer1 applied first).
- Parameter registration: `list(EncoderStack().parameters())` is non-empty and contains the parameters of all 6 layers (e.g., total parameter count equals 6 times the per-layer parameter count of a standalone `EncoderLayer`).
- `N=0` case: `EncoderStack(N=0).forward(x, src_mask)` returns `x` unchanged (identity, same object or element-wise equal).

## Out of Scope

- Construction of `EncoderLayer` internals (owned by the `encoder_layer` task).
- Embedding lookup, positional encoding, and their summation (owned by upstream tasks).
- Source mask creation from padding tokens (owned by the caller / `transformer_model`).
- Decoder stack and cross-attention consumption of `output`.

## Open Questions

None.