
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import asyncio

load_dotenv()

# Task 1: Model initialization
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.2,
    max_completion_tokens=1000
)

questions = [
    "What is Python?",
    "What is FastAPI?",
    "What is LangChain?"
]


# Task 2: Synchronous execution

def sync_operations():

    # Invoke
    print("\n--- INVOKE ---")
    result = llm.invoke("What is OpenAI?")
    print(result.content)

    # Stream
    print("\n--- STREAM ---")
    for chunk in llm.stream("Explain Python"):
        print(chunk.content, end="", flush=True)

    # Batch
    print("\n\n--- BATCH ---")
    results = llm.batch(questions)

    for response in results:
        print(response.content)


# Task 3: Asynchronous execution

async def async_operations():

    # Async invoke
    print("\n--- AINVOKE ---")
    result = await llm.ainvoke("What is OpenAI?")
    print(result.content)

    # Async stream
    print("\n--- ASTREAM ---")
    async for chunk in llm.astream("Explain asynchronous Python"):
        print(chunk.content, end="", flush=True)

    # Async batch
    print("\n\n--- ABATCH ---")
    results = await llm.abatch(questions)

    for response in results:
        print(response.content)


# Task 4: Token usage

def token_usage():
    response = llm.invoke("Explain LangChain briefly.")

    print("\n--- TOKEN USAGE ---")
    print(response.usage_metadata)


if __name__ == "__main__":
    sync_operations()
    asyncio.run(async_operations())
    token_usage()
