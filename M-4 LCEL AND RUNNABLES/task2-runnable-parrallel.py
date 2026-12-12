import json
from typing import Any, Dict, List
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

customers: List[Dict[str, Any]] = [
    {
        "customer_id": 101,
        "name": "Ali Khan",
        "total_orders": 15,
        "total_spent": 4500,
        "recent_purchases": ["Laptop", "Keyboard", "Mouse"],
    },
    {
        "customer_id": 102,
        "name": "Sara Ahmed",
        "total_orders": 4,
        "total_spent": 1200,
        "recent_purchases": ["Monitor", "USB-C Hub"],
    },
    {
        "customer_id": 103,
        "name": "Bilal Tariq",
        "total_orders": 0,  # Edge case: zero orders
        "total_spent": 0,
        "recent_purchases": [],
    },
]


def calculate_average_order_value(customer: Dict[str, Any]) -> float:
    """Calculates average order value safely, avoiding ZeroDivisionError."""
    total_orders = customer.get("total_orders", 0)
    total_spent = customer.get("total_spent", 0.0)
    if total_orders <= 0:
        return 0.0
    return round(total_spent / total_orders, 2)


def classify_customer(customer: Dict[str, Any]) -> str:
    """Assigns a loyalty tier based on total_spent."""
    total_spent = customer.get("total_spent", 0)
    if total_spent >= 3000:
        return "VIP"
    elif total_spent >= 1000:
        return "Premium"
    return "Regular"


def generate_purchase_summary(customer: Dict[str, Any]) -> str:
    """Builds a readable summary string of recent purchases."""
    name = customer.get("name", "Customer")
    purchases = customer.get("recent_purchases", [])
    if not purchases:
        return f"{name} has no recent purchases."
    items = ", ".join(purchases)
    return f"{name} recently purchased {len(purchases)} item(s): {items}."


# Wrap Python functions into LangChain Runnables
aov_runnable = RunnableLambda(calculate_average_order_value)
tier_runnable = RunnableLambda(classify_customer)
summary_runnable = RunnableLambda(generate_purchase_summary)


compute_metrics = RunnableParallel(
    average_order_value=aov_runnable,
    customer_tier=tier_runnable,
    purchase_summary=summary_runnable,
)

passthrough_chain = RunnablePassthrough()

customer_pipeline = (
    RunnablePassthrough()
    | RunnablePassthrough.assign(
        average_order_value=aov_runnable,
        customer_tier=tier_runnable,
        purchase_summary=summary_runnable,
    )
)

if __name__ == "__main__":
    print("--- 1. RunnablePassthrough (Unchanged Input) ---")
    unchanged = passthrough_chain.invoke(customers[0])
    print(json.dumps(unchanged, indent=4))

    print("\n--- 2. RunnableParallel (Computed Metrics Only) ---")
    metrics_only = compute_metrics.invoke(customers[0])
    print(json.dumps(metrics_only, indent=4))

    print("\n--- 3. Complete Pipeline: invoke() on Single Customer ---")
    single_enriched = customer_pipeline.invoke(customers[0])
    print(json.dumps(single_enriched, indent=4))

    print("\n--- 4. Complete Pipeline: batch() on Three Customers ---")
    batch_enriched = customer_pipeline.batch(customers)
    print(json.dumps(batch_enriched, indent=4))