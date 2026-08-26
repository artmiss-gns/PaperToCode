# Task: task_1

## Purpose
An InventoryManager class that tracks items, their prices, and available stock quantities.

## Interface
```python
class InventoryManager:
    def add_item(self, item_id: str, name: str, price: float, quantity: int) -> None: ...
    def get_item(self, item_id: str) -> dict | None: ...
    def update_stock(self, item_id: str, quantity_change: int) -> None: ...
```

## Algorithm
1. Store items in a dictionary by `item_id`. The dictionary should store `name`, `price`, and `quantity`.
2. `add_item` adds a new item or updates an existing item if it already exists (adding to the quantity).
3. `get_item` returns a dictionary with the item's details, or `None` if the item does not exist.
4. `update_stock` modifies the stock quantity by `quantity_change` (which can be negative).

## Edge Cases & Failure Mode Analysis
- If `update_stock` results in a quantity less than 0, it must raise a `ValueError("Insufficient stock")` and NOT modify the original stock.
- If `update_stock` is called on a non-existent item, it must raise `KeyError("Item not found")`.

## Acceptance Criteria
1. Properly manages item addition and retrieval.
2. Prevents stock from falling below zero.
3. Raises correct exceptions on invalid operations.
