from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

load_dotenv()


# 1. Initialize the model
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)


# 2. Create the prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a professional customer support assistant.

        Answer based on the customer's conversation history.
        Be concise, accurate, and professional.
        """
    ),
    MessagesPlaceholder(
        variable_name="chat_history",
        optional=True,
        n_messages=6,
        ),
    ("human", "{question}")
])


# 3. Prepare conversation history
chat_history = [
    ("human", "I purchased a laptop last week."),
    ("ai", "What issue are you experiencing?"),
    ("human", "The battery drains very quickly."),
    ("ai", "Have you tried updating the battery drivers?")
]


# 4. Prepare the latest question
user_1_input = {
    "chat_history": chat_history,
    "question": "How do I update the battery drivers?"
}

user_2_input = {
    "question": "How do I update the battery drivers?"
}

# 5. Format the prompt
user_1_prompt_value = prompt.invoke(user_1_input)
user_2_prompt_value = prompt.invoke(user_2_input)

print("FORMATTED PROMPT:")
print(user_1_prompt_value)
print(user_2_prompt_value)


# 6. Send the prompt to the model
user_1_response = llm.invoke(user_1_prompt_value)
user_2_response = llm.invoke(user_2_prompt_value)

print("\nAI RESPONSE:")
print(user_1_response.content)
print(user_2_response.content)