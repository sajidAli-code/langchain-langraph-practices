import os
from pydantic import BaseModel, EmailStr, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

# 1. Customer Pydantic Model
class Customer(BaseModel):
    name: str = Field(..., description="Full name of the customer")
    email: EmailStr = Field(..., description="Valid customer email address")
    total_orders: int = Field(..., ge=0, description="Total number of completed orders")
    total_spent: float = Field(..., ge=0.0, description="Cumulative spend in USD")
    recent_purchases: list[str] = Field(
        default_factory=list, description="List of recently purchased items"
    )


# 2. Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a senior retail customer analytics assistant. Analyze the provided "
            "customer profile and return a clear, structured response covering:\n"
            "1. Purchasing Behavior Summary\n"
            "2. Customer Tier Classification (choose strictly one: Regular, Premium, or VIP)\n"
            "3. Recommended Product Category (suggest exactly one relevant category)\n"
            "4. Classification Rationale (brief explanation based on order frequency and spend)",
        ),
        (
            "human",
            "Analyze the following customer:\n"
            "- Name: {name}\n"
            "- Email: {email}\n"
            "- Total Orders: {total_orders}\n"
            "- Total Spent: ${total_spent:.2f}\n"
            "- Recent Purchases: {recent_purchases}",
        ),
    ]
)

# 3. Initialize the LLM and Output Parser
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
)
parser = StrOutputParser()

# 4. Build Two Pipelines (Sharing the same prompt, model, and parser)
# Pipeline A — Explicit RunnableSequence
chain_a = RunnableSequence(
    first=prompt,
    middle=[llm],
    last=parser,
)

# Pipeline B — LCEL Pipe Operator
chain_b = prompt | llm | parser


def prepare_customer_input(raw_data: dict) -> dict:
    """Validate raw customer data via Pydantic and serialize for ChatPromptTemplate."""
    validated_customer = Customer(**raw_data)
    payload = validated_customer.model_dump()
    payload["recent_purchases"] = ", ".join(payload["recent_purchases"]) or "None"
    return payload


# 5. Execute the Pipelines
if __name__ == "__main__":
    # Sample raw customer records
    raw_single_customer = {
        "name": "Elena Rostova",
        "email": "elena.rostova@example.com",
        "total_orders": 24,
        "total_spent": 3450.75,
        "recent_purchases": [
            "Noise-Cancelling Headphones",
            "Mechanical Keyboard",
            "4K USB-C Monitor",
        ],
    }

    raw_batch_customers = [
        {
            "name": "Marcus Vance",
            "email": "m.vance@example.com",
            "total_orders": 3,
            "total_spent": 145.00,
            "recent_purchases": ["Cotton T-Shirt", "Running Socks"],
        },
        {
            "name": "Sophia Chen",
            "email": "sophia.chen@example.com",
            "total_orders": 11,
            "total_spent": 980.50,
            "recent_purchases": ["Espresso Machine", "Burr Coffee Grinder", "Ceramic Mugs"],
        },
    ]

    # Step 1: Validate single input via Pydantic
    single_input = prepare_customer_input(raw_single_customer)

    print("=== SINGLE EXECUTION: invoke() ===")
    print("\n--- Pipeline A (RunnableSequence) ---")
    result_a_single = chain_a.invoke(single_input)
    print(result_a_single)

    print("\n--- Pipeline B (LCEL Pipe) ---")
    result_b_single = chain_b.invoke(single_input)
    print(result_b_single)

    # Step 2: Validate batch inputs via Pydantic
    batch_inputs = [prepare_customer_input(c) for c in raw_batch_customers]

    print("\n=== BATCH EXECUTION: batch() ===")
    results_a_batch = chain_a.batch(batch_inputs)
    results_b_batch = chain_b.batch(batch_inputs)

    for idx, customer in enumerate(batch_inputs):
        print(f"\nCustomer: {customer['name']}")
        print(f"[Pipeline A Output]:\n{results_a_batch[idx]}\n")
        print(f"[Pipeline B Output]:\n{results_b_batch[idx]}")
        print("-" * 50)