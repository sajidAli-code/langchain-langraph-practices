import json
from typing import Any, Dict, List
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSerializable
from langchain_openai import ChatOpenAI

# 1. Create a Runnable Pipeline (LCEL)
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an e-commerce copywriter. Write a concise, compelling "
            "2-sentence product description.",
        ),
        (
            "human",
            "Product Name: {product_name}\nCategory: {category}",
        ),
    ]
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
parser = StrOutputParser()

# Compose using LCEL pipe operator (|)
product_chain: RunnableSerializable[Dict[str, Any], str] = prompt | llm | parser


def main() -> None:
    # 2. Input and Output Schemas
    print("=== 2. Input & Output Schemas ===")
    input_schema = product_chain.get_input_schema().model_json_schema()
    output_schema = product_chain.get_output_schema().model_json_schema()

    print("Input Schema:")
    print(json.dumps(input_schema, indent=2))
    print("\nOutput Schema:")
    print(json.dumps(output_schema, indent=2))

    # 3. Normal Execution (.invoke())
    print("\n=== 3. Single Execution (.invoke) ===")
    single_product: Dict[str, str] = {
        "product_name": "Wireless Headphones",
        "category": "Electronics",
    }
    single_result: str = product_chain.invoke(single_product)
    print(f"Input: {single_product}")
    print(f"Output: {single_result}")

    # 4. Streaming Execution (.stream())
    print("\n=== 4. Streaming Execution (.stream) ===")
    print("Streaming output: ", end="", flush=True)
    for chunk in product_chain.stream(single_product):
        print(chunk, end="", flush=True)
    print()  # Newline after stream finishes

    # 5. Batch Execution (.batch() with max_concurrency=2)
    print("\n=== 5. Batch Execution (.batch, max_concurrency=2) ===")
    products: List[Dict[str, str]] = [
        {"product_name": "Wireless Headphones", "category": "Electronics"},
        {"product_name": "Running Shoes", "category": "Footwear"},
        {"product_name": "Coffee Maker", "category": "Home Appliances"},
        {"product_name": "Smart Watch", "category": "Electronics"},
    ]

    batch_results: List[str] = product_chain.batch(
        products,
        config={"max_concurrency": 2},
    )

    for item, description in zip(products, batch_results):
        print(f"- {item['product_name']} ({item['category']}): {description}")

    # 6. Error Handling (.batch() with return_exceptions=True)
    print("\n=== 6. Error Handling (return_exceptions=True) ===")
    mixed_products: List[Dict[str, Any]] = [
        {"product_name": "Wireless Headphones", "category": "Electronics"},
        {"product_name": "Broken Entry"},  # Missing required 'category' key
        {"product_name": "Smart Watch", "category": "Electronics"},
    ]

    safe_results: List[Any] = product_chain.batch(
        mixed_products,
        config={"max_concurrency": 2},
        return_exceptions=True,
    )

    for idx, res in enumerate(safe_results):
        if isinstance(res, Exception):
            print(f"[{idx}] FAILED -> {type(res).__name__}: {res}")
        else:
            print(f"[{idx}] SUCCESS -> {res}")


if __name__ == "__main__":
    main()