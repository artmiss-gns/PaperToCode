# Task: task_3

## Purpose
A circuit breaker wrapping backend calls with state transitions.

## Interface
```python
class CircuitOpenException(Exception): pass

class CircuitBreaker:
    def __init__(self, failure_threshold: int, recovery_timeout: float): ...
    def call(self, func, *args, **kwargs): ...
```

## Algorithm
1. Start in CLOSED state. Route calls normally.
2. If calls fail (raise Exception) `failure_threshold` times in a row, transition to OPEN state.
3. In OPEN state, immediately raise `CircuitOpenException` without calling `func`.

## Edge Cases & Failure Mode Analysis
- The transition conditions from OPEN to HALF_OPEN and HALF_OPEN back to CLOSED or OPEN are completely unspecified in this document. 
Most dangerous failure mode: The circuit breaker gets permanently stuck in OPEN state because recovery was not implemented.

## Acceptance Criteria
1. Tracks failures and transitions to OPEN.
2. Prevents calls in OPEN state.

## Open Questions
- Under what exact conditions do we transition to HALF_OPEN? 
- What happens if a call succeeds/fails in the HALF_OPEN state?
