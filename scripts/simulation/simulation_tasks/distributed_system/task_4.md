# Task: task_4

## Purpose
A request router that takes incoming simulated requests, consults the rate limiter, checks the cache, and dispatches to mock backend handlers wrapped in a circuit breaker.

## Interface
```python
class RequestRouter:
    def __init__(self, limiter, cache, breaker): ...
    def route_request(self, client_id: str, request_path: str) -> str: ...
```

## Algorithm
1. Check `limiter.allow_request(client_id)`. If False, return "429 Too Many Requests".
2. Check `cache.get(request_path)`. If found, return the cached value.
3. Call `breaker.call(backend_handler, request_path)`. There should be 2 mock handlers (e.g., "/fast" always succeeds, "/fail" always raises ValueError).
4. Cache the successful response and return it. Handle `CircuitOpenException` by returning "503 Service Unavailable".

## Edge Cases & Failure Mode Analysis
- Handling `CircuitOpenException` cleanly without crashing.

## Acceptance Criteria
1. Enforces rate limits.
2. Returns cached responses.
3. Calls mock backends appropriately and catches breaker exceptions.
