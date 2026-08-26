# Task: data_preprocessor

## Purpose
A highly robust data preprocessing module that ingests raw JSON payloads, normalizes temporal and categorical features, handles missing values via median imputation, and outputs a strict schema-validated dictionary. Serves as the primary ingress layer for the downstream orchestrator.

## Interface

```python
from typing import Dict, Any

class DataPreprocessor:
    def __init__(self, strict_mode: bool = True, default_impute_val: float = 0.0):
        ...

    def process(self, raw_data: Dict[str, Any]) -> Dict[str, Any]:
        ...
```

Returns `output`: `Dict[str, Any]` matching the canonical internal schema.

Internal State:
- `strict_mode`: `bool`. If true, raises `ValueError` on completely malformed inputs instead of warning.
- `default_impute_val`: `float`. Fallback value if median cannot be computed.

## Algorithm

1. Assert `raw_data` is a dictionary. If not, raise `TypeError`.
2. Extract the `timestamp` field. If missing, inject the current UTC epoch time. If present but string, attempt to parse ISO-8601. If parsing fails and `strict_mode` is True, raise `ValueError`. If False, fallback to current UTC.
3. Extract `categorical_features` (expected to be a list of strings). Map each string to its lowercase, whitespace-stripped equivalent. Drop duplicates.
4. Extract `numerical_features` (expected to be a list of floats). 
   - Identify `None` or `NaN` values.
   - Compute the median of the valid numbers.
   - Impute the missing values with the median. If no valid numbers exist, use `default_impute_val`.
5. Construct the final dictionary:
   - `ts_normalized`: The resolved timestamp.
   - `cats`: The cleaned categorical list.
   - `nums`: The imputed numerical list.
   - `is_valid`: Boolean flag set to `True`.
6. Return the constructed dictionary.

## Edge Cases & Failure Mode Analysis
- `raw_data` is completely empty: The module should still succeed, outputting current timestamp, empty `cats`, empty `nums`, and `is_valid=True`.
- `categorical_features` contains non-string types: silently cast to string before cleaning.
- `numerical_features` contains string representations of numbers: cast to float. If cast fails, treat as missing (`NaN`).

Most dangerous failure mode: In-place mutation of the input `raw_data`. The method MUST create a new dictionary and new lists, otherwise it might corrupt the caller's memory state. A test must verify that `raw_data` remains completely unmodified after `process()` completes.

## Acceptance Criteria
- Construct `DataPreprocessor(strict_mode=True)`. Feed `{"timestamp": "2023-01-01T12:00:00Z", "categorical_features": [" A ", "b", "A"], "numerical_features": [1.0, None, 3.0]}`. Result must equal `{"ts_normalized": 1672574400.0, "cats": ["a", "b"], "nums": [1.0, 2.0, 3.0], "is_valid": True}`.
- Verify `raw_data` is not mutated.
- Feed `strict_mode=True` with `timestamp` = `"invalid"`. Must raise `ValueError`.
- Feed `strict_mode=False` with `timestamp` = `"invalid"`. Must fallback to current epoch and not raise.

## Out of Scope
- Any downstream machine learning inference.
- Database writing or logging.
- Type checking beyond the basic assertions mentioned.

## Open Questions
- What epoch precision is required (seconds vs milliseconds)? The algorithm specifies UTC epoch time; seconds are assumed standard but might require clarification in future iterations.
