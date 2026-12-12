from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    model='gpt-4.1-mini',
    temperature=0.3
)
json_props = """
{
    "name": str,
    "age": int,
    "email": email,
    "profession": str,
    "skills": str[]
}
"""
ins_prompt = ChatPromptTemplate([
    (
        "system",
        "You are a customer information extraction assistant."
    ),
    (
        "human",
        """
        Extract customer information from the following text:

        {customer_text}

        Follow these formatting instructions:
        {format_instructions}

        JSON fields should be as following:
        {json_fields_input}
        """
    )
])

parser = JsonOutputParser()
format_instructions = parser.get_format_instructions()

prompt_value = ins_prompt.invoke({
    "customer_text": "Sarah is 28 years old and works as a backend developer. She has nodejs and express main skills set. You can contact her using sarah.official@gmail.com.",
    "format_instructions": format_instructions,
    "json_fields_input": json_props
})

response = llm.invoke(prompt_value)

json_value = parser.invoke(response)

print(json_value)
print(type(json_value))

print("----- CV Details -----\n")
for key, value in json_value.items():
    print(key, ": ", value, "\n")