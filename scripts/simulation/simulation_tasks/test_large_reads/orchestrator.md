# Task: orchestrator

## Purpose
The central coordinator that instantiates the `DataPreprocessor`, routes a batch of inputs through it, and aggregates the results into a final summary report. 

## Interface

```python
from typing import List, Dict, Any
from data_preprocessor import DataPreprocessor

class Orchestrator:
    def __init__(self, preprocessor: DataPreprocessor):
        ...

    def run_batch(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        ...
```

Returns `output`: `Dict[str, Any]` containing summary statistics.

## Algorithm

1. Initialize `success_count = 0`, `failure_count = 0`, `processed_records = []`.
2. Iterate over each item in `batch`:
   - Pass the item to `preprocessor.process()`.
   - If it succeeds, append the result to `processed_records` and increment `success_count`.
   - If it raises `ValueError` or `TypeError`, increment `failure_count` and skip.
3. Compute the `average_nums_length`: the average length of the `nums` array across all successfully processed records. If `success_count == 0`, this is 0.0.
4. Construct and return the summary dictionary:
   - `total_received`: Length of `batch`.
   - `successes`: `success_count`.
   - `failures`: `failure_count`.
   - `avg_nums_len`: `average_nums_length`.

## Edge Cases & Failure Mode Analysis
- `batch` is empty: Returns `total_received=0`, `successes=0`, `failures=0`, `avg_nums_len=0.0`.
- Unexpected Exceptions: Any exception other than `ValueError` or `TypeError` must NOT be caught; it should crash the orchestrator immediately to signal a critical infrastructure bug.

## Acceptance Criteria
- Construct `Orchestrator` with a valid `DataPreprocessor`. Feed an empty list. Assert all counts are 0.
- Feed a batch of 3 items (2 valid, 1 designed to trigger `TypeError`). Assert `successes=2`, `failures=1`, and `avg_nums_len` is correctly calculated.
- Feed an item designed to raise `KeyError` (mock the preprocessor to do this). Assert the orchestrator raises the `KeyError` and does not suppress it.

## Out of Scope
- Parallel processing or multithreading of the batch.
- Retries on failure.

## Open Questions
- None.
