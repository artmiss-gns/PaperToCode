# Task: task_2

## Purpose
A ShoppingCart class that allows users to add and remove items, computing the total cost based on the InventoryManager.

## Interface
```python
class ShoppingCart:
    def __init__(self, inventory_manager): ...
    def add_to_cart(self, item_id: str, quantity: int) -> bool: ...
    def remove_from_cart(self, item_id: str, quantity: int) -> None: ...
    def get_total(self) -> float: ...
```

## Algorithm
1. The cart should track the quantities of each `item_id` added.
2. `add_to_cart` checks if the `inventory_manager` has enough stock (without actually modifying the inventory stock yet). If it does, add it to the cart and return True. Otherwise return False.
3. `remove_from_cart` removes the specified quantity from the cart. If the quantity drops to 0 or below, remove the item entirely.
4. `get_total` computes the total price by looking up the current prices in the `inventory_manager` for all items in the cart.

## Edge Cases & Failure Mode Analysis
- The user might try to add an item that doesn't exist in the inventory. `add_to_cart` should return False in this case.
- Ensure float precision issues are minimized when summing up the total (use standard float addition).

## Acceptance Criteria
1. Properly tracks items in the cart.
2. Correctly calculates the total cost.
3. Verifies stock availability before allowing items to be added.
