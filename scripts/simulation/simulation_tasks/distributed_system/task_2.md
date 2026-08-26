# Task: task_2

## Purpose
An LRU cache with TTL eviction used to cache responses.

## Interface
```python
class TTLLRUCache:
    def __init__(self, capacity: int, ttl_seconds: float): ...
    def get(self, key: str) -> str | None: ...
    def put(self, key: str, value: str) -> None: ...
```

## Algorithm
1. Store items with their insertion/update time.
2. On `get()`, if the item is expired based on `ttl_seconds`, remove it and return `None`. Otherwise, return the value and move it to the most-recently-used position.
3. On `put()`, insert/update the value and timestamp. Evict the least-recently-used item if capacity is exceeded.

## Edge Cases & Failure Mode Analysis
- TTL expiration logic during `get` must trigger eviction before returning.
Most dangerous failure mode: Returning expired items.

## Acceptance Criteria
1. Evicts least recently used items when over capacity.
2. Evicts items on `get` if their TTL has expired.
