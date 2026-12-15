"""Split one product's stock between stores before demand is known.

Each store has two equally likely sales forecasts, low and high.
A unit sold earns the store's margin. Unsold units earn nothing.
Choose shipments to maximize expected profit. Products can be solved
independently when they share no limits such as truck space.
"""

import plira as pla


def build(margins, *, integer=True):
    """Return a model and shipment quantities in store order."""
    model = pla.Model()
    stock = model.parameter("stock")
    shipments = []
    profit = 0
    for i, margin in enumerate(margins):
        low = model.parameter(f"low_{i}")
        high = model.parameter(f"high_{i}")
        quantity = model.variable(f"ship_{i}", ub=high, integer=integer)
        # Only the high-demand outcome sells units beyond the low forecast.
        expected_sales = quantity - 0.5*pla.relu(quantity - low)
        profit += margin * expected_sales
        shipments.append(quantity)
    model.constraint(sum(shipments) <= stock)
    model.minimize(-profit)
    return model, tuple(shipments)


if __name__ == "__main__":
    # Margins stay fixed. Stock and demand forecasts can change on each call.
    # Margins per sale are $6 at A and $4 at B.
    # Demand is 3 or 9 units at A and 5 or 8 at B.
    model, shipments = build([6, 4])
    solver = model.compile()
    forecast = dict(low_0=3, high_0=9, low_1=5, high_1=8)
    print(solver.solve(stock=8, **forecast)[shipments])   # (3, 5)
    print(solver.solve(stock=10, **forecast)[shipments])  # (5, 5)
    forecast["low_0"] = 5
    print(solver.solve(stock=8, **forecast)[shipments])   # (5, 3)
