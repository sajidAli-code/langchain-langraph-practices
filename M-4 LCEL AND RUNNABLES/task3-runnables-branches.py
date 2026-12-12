import json
from typing import Any, Dict, Optional
from langchain_core.runnables import (
    RunnableBranch,
    RunnableConfig,
    RunnableLambda,
)

def normalize_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Strips message whitespace and lowercases customer_type and category."""
    return {
        "customer_id": payload.get("customer_id"),
        "customer_type": str(payload.get("customer_type", "")).strip().lower(),
        "category": str(payload.get("category", "")).strip().lower(),
        "message": str(payload.get("message", "")).strip(),
    }


normalizer = RunnableLambda(normalize_input)

def mock_llm_responder(
    payload: Dict[str, Any],
    config: Optional[RunnableConfig] = None,
    *,
    route_label: str = "General",
    temperature: float = 0.7,
    max_tokens: int = 256,
) -> Dict[str, Any]:
    """
    Simulates an LLM invocation that accepts bound model arguments
    (temperature, max_tokens, route_label) and inspects propagated RunnableConfig.
    """
    cfg = config or {}
    return {
        "customer_id": payload["customer_id"],
        "customer_type": payload["customer_type"],
        "category": payload["category"],
        "route": route_label,
        "bound_params": {
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        "response": f"[{route_label}] Processed message: '{payload['message']}'",
        "propagated_config": {
            "run_name": cfg.get("run_name"),
            "tags": cfg.get("tags", []),
            "metadata": cfg.get("metadata", {}),
        },
    }


base_handler = RunnableLambda(mock_llm_responder)

# Use .bind() to attach fixed model invocation arguments per route
premium_refund_handler = base_handler.bind(
    route_label="Premium refund",
    temperature=0.1,
    max_tokens=512,
)
premium_tracking_handler = base_handler.bind(
    route_label="Premium tracking",
    temperature=0.0,
    max_tokens=256,
)
premium_general_handler = base_handler.bind(
    route_label="Premium general",
    temperature=0.4,
    max_tokens=512,
)
standard_support_handler = base_handler.bind(
    route_label="Standard support",
    temperature=0.5,
    max_tokens=300,
)
default_support_handler = base_handler.bind(
    route_label="Default support",
    temperature=0.7,
    max_tokens=200,
)

# Sub-branch for Premium customers based on request category
premium_category_branch = RunnableBranch(
    (lambda x: x["category"] == "refund", premium_refund_handler),
    (lambda x: x["category"] == "order_status", premium_tracking_handler),
    premium_general_handler,  # Fallback for other premium categories
)

# Top-level branch routing by customer_type
customer_routing_branch = RunnableBranch(
    (lambda x: x["customer_type"] == "premium", premium_category_branch),
    (lambda x: x["customer_type"] == "regular", standard_support_handler),
    default_support_handler,  # Fallback for guest / unknown customer types
)


support_pipeline = normalizer | customer_routing_branch

if __name__ == "__main__":
    test_cases: list[Dict[str, Any]] = [
        {
            "customer_id": 101,
            "customer_type": "premium",
            "category": "  REFUND ",
            "message": "   I want to refund my order.   ",
        },
        {
            "customer_id": 102,
            "customer_type": "premium",
            "category": "Order_Status",
            "message": "Where is my package?",
        },
        {
            "customer_id": 103,
            "customer_type": "premium",
            "category": "general",
            "message": "Can I update my shipping address?",
        },
        {
            "customer_id": 104,
            "customer_type": "regular",
            "category": "refund",
            "message": "Requesting a return label.",
        },
        {
            "customer_id": 105,
            "customer_type": "guest",
            "category": "general",
            "message": "Do you ship internationally?",
        },
    ]

    for idx, request in enumerate(test_cases, start=1):
        # Define runtime RunnableConfig per invocation
        runtime_config: RunnableConfig = {
            "run_name": f"support_request_{request['customer_id']}",
            "tags": [
                "ecommerce-support",
                f"tier:{request['customer_type'].strip().lower()}",
            ],
            "metadata": {
                "customer_id": request["customer_id"],
                "env": "production",
                "pipeline_version": "1.0",
            },
        }

        result = support_pipeline.invoke(request, config=runtime_config)
        print(f"=== Test Case {idx}: Expected -> {result['route']} ===")
        print(json.dumps(result, indent=4))