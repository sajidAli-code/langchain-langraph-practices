
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

def task():

    messages = [
        SystemMessage(
            content="You are a professional backend developer."
        )
    ]

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.7,
        max_completion_tokens=1500
    )

    print("----- Chatify -----")
    print("Type 'exit' to end the conversation.\n")

    while True:

        user_message = input("You: ").strip()

        if user_message.lower() == "exit":
            break

        if not user_message:
            continue

        human_message = HumanMessage(content=user_message)
        messages.append(human_message)

        try:
            ai_message = llm.invoke(messages)
            messages.append(ai_message)

            print("AI:", ai_message.content, "\n")

        except Exception as error:
            print("API Error:", error)

            # Remove the unanswered HumanMessage.
            messages.pop()

    print("\n----- Conversation Summary -----")
    print("Total messages:", len(messages))
    print("User and AI messages:", len(messages) - 1)

if __name__ == "__main__":
    task()
