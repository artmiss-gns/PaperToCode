# Task: task_5

## Purpose
Integration script (`main.py`) that wires the router, limiter, cache, and breaker together.

## Interface
```python
def main(): ...
```

## Algorithm
1. Instantiate `RateLimiter(capacity=2, refill_rate_per_sec=1.0)`.
2. Instantiate `TTLLRUCache(capacity=5, ttl_seconds=2.0)`.
3. Instantiate `CircuitBreaker(failure_threshold=3, recovery_timeout=1.0)`.
4. Instantiate `RequestRouter`.
5. Simulate a batch of requests (some fast, some failing, some exceeding rate limits) and print a summary.

## Edge Cases & Failure Mode Analysis
- Incorrect wiring of dependencies.

## Acceptance Criteria
1. Runs without crashing.
2. Prints a valid summary of successful, rate-limited, and failed requests.
