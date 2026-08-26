# Task: task_1

## Purpose
A simple calculator class that supports basic arithmetic operations.

## Interface
```python
class Calculator:
    def add(self, a: float, b: float) -> float: ...
    def subtract(self, a: float, b: float) -> float: ...
    def multiply(self, a: float, b: float) -> float: ...
    def divide(self, a: float, b: float) -> float: ...
```

## Algorithm
1. `add`, `subtract`, and `multiply` just return the basic python math operations.
2. `divide` must check if `b` is 0. If so, raise a `ValueError("Cannot divide by zero")`. Otherwise return `a / b`.

## Edge Cases & Failure Mode Analysis
- Floating point precision issues are acceptable.
- Division by zero is the primary edge case.

## Acceptance Criteria
1. All four methods work for positive and negative floats.
2. Division by zero raises `ValueError`.
