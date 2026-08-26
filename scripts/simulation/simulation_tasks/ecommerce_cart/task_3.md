# Task: task_3

## Purpose
An OrderProcessor that finalizing the purchase of a ShoppingCart, deducting stock from the inventory, and generating a receipt.

## Interface
```python
class OrderProcessor:
    def __init__(self, inventory_manager): ...
    def checkout(self, cart) -> dict: ...
```

## Algorithm
1. Iterate through all items in the `ShoppingCart` instance.
2. For each item, deduct the purchased quantity from the `InventoryManager` using `update_stock`.
3. If `update_stock` raises a `ValueError` (due to stock shortage that happened between adding to cart and checkout), the entire checkout process must fail: you must roll back any stock deductions you already made during this checkout, and raise `ValueError("Checkout failed due to insufficient stock")`.
4. If successful, return a receipt dictionary containing:
   - `total_paid`: the total cost of the cart.
   - `items`: a list of dictionaries, each containing `item_id`, `quantity`, and `subtotal`.

## Edge Cases & Failure Mode Analysis
- Transactional integrity is critical: if one item fails, the inventory must revert to its exact state before `checkout` was called.

## Acceptance Criteria
1. Properly deducts stock from the inventory.
2. Generates an accurate receipt.
3. Implements strict rollback on stock failures.
