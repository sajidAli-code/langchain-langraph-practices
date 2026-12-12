from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import asyncio

load_dotenv()

async def task():

    print("Enter following requirements:")
    p_name = input("Product Name: ")
    p_cat = input("Product Category: ")
    p_features = input("Product features (comma seperated): ")
    target_aud = input("Target Audience: ")
    writting_tone = input("Writing Tone: ")

    prompt = PromptTemplate.from_template("""
    You are an expert e-commerce copywriter.

    Product Name: {product_name}
    Product Category: {product_category}
    Product Features: {product_features}
    Target Audience: {target_audience}
    Writing Tone: {writing_tone}

    Generate a compelling 100-150 word product description.
    Highlight features, benefits, and customer value.
    Avoid unsupported claims.

    Return:
    1. Product Title
    2. Product Description
    3. Three Key Benefits
    """)

    prompt_value = prompt.invoke({
        "product_name": p_name,
        "product_category": p_cat,
        "product_features": p_features,
        "target_audience": target_aud,
        "writing_tone": writting_tone
    })

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.2,
        max_completion_tokens=500
    )

    print("\nGenerating Product Description...\n")
    result = llm.invoke(prompt_value)
    print(result.content)

if __name__ == "__main__":
    asyncio.run(task())
