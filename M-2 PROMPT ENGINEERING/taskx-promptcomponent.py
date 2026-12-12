from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


# 1. Initialize the model
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

role_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert customer support ticket classifier."
    )
])

classification_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Classify the ticket into exactly one category:

        - Billing
        - Technical
        - Account
        - General

        Classification rules:
        - Payment and refund issues belong to Billing.
        - Software errors belong to Technical.
        - Login and registration issues belong to Account.
        - Other inquiries belong to General.
        """
    )
])

response_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Follow these instructions:
        - Identify the most appropriate category.
        - Explain the classification briefly.
        - Do not invent information.
        """
    )
])

ticket_prompt = ChatPromptTemplate.from_messages([
    (
        "human",
        """
        Customer ticket:

        {ticket}

        Customer type:

        {customer_type}
        """
    )
])

final_prompt = (
    role_prompt
    + classification_prompt
    + response_prompt
    + ticket_prompt
)

print(final_prompt.input_variables)

customer_1_prompt = final_prompt.invoke({
    "customer_type": "Premium",
    "ticket": "My payment was deducted, but I never received an order confirmation."
})

customer_2_prompt = final_prompt.invoke({
    "customer_type": "Regular",
    "ticket": "I am unable to log into my account."
})

print(customer_1_prompt)
print(customer_2_prompt)

resp1 = llm.invoke(customer_1_prompt)
resp2 = llm.invoke(customer_2_prompt)

print(resp1.content)
print(resp2.content)