# Task: task_1

## Purpose
A token-bucket rate limiter class (`RateLimiter`) for per-client rate limiting.

## Interface
```python
class RateLimiter:
    def __init__(self, capacity: int, refill_rate_per_sec: float): ...
    def allow_request(self, client_id: str) -> bool: ...
```

## Algorithm
1. Store tokens and last refill time per client_id.
2. On `allow_request(client_id)`, refill the tokens based on time elapsed since the last refill and `refill_rate_per_sec`, capped at `capacity`.
3. If tokens >= 1, decrement by 1 and return True.
4. Else, return False.

## Edge Cases & Failure Mode Analysis
- Float precision on refill timing.
- Thread-safety is strictly required (must use locks).
Most dangerous failure mode: Race conditions on concurrent access.

## Acceptance Criteria
1. Accurately allow bursts up to `capacity`.
2. Refill at the specified rate over time.
3. Thread-safe execution under concurrent access.
