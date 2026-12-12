from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import asyncio

load_dotenv()

async def task():

    language = input("Programming Language: ")
    diffi = input("Difficulty: ")
    topic = input("Topic: ")

    prompt = f"""
    You are a professional interviewer with 10 years of experience.
    Create five interview questions on the topic of {topic} from the language {language} with difficulty level as {diffi}.
    Add the short answer for each.
    Rules:
    1. Return questions in a numbered format.
    """

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.2,
        max_completion_tokens=500
    )

    print("\nGenerating interview questions...\n")
    async for chunk in llm.astream(prompt):
        print(chunk.content, end="", flush=True)

if __name__ == "__main__":
    asyncio.run(task())
