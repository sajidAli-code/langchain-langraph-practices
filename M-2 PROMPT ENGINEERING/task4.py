from openai.types import model
from operator import mod
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

def task():
    print("Provide the following instructions.\n")
    system_ins = input("Enter a system instruction for the model: ")
    human_ins = input("Enter a human message for model: ")
 

    messages = [
        SystemMessage(content=system_ins),
        HumanMessage(content=human_ins)
    ]

    for message in messages:
        print("Message Class Name:", message.__class__)
        print("Message Type: ", message.type)
        print("Message content: ", message.content)

    
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.7,
        max_completion_tokens=1500
    )

    ai_message = llm.invoke(messages)

    print("Message Class Name:", ai_message.__class__)
    print("Message Type: ", ai_message.type)
    print("Message content: ", ai_message.content)

if __name__ == "__main__":
    task()