from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, EmailStr
from dotenv import load_dotenv

load_dotenv()

class Customer(BaseModel):
    name: str = Field(
        description="Customer full name",
        min_length=2
    )
    age: int = Field(
        description="Customer age",
        gt=0
    )
    email: EmailStr = Field(
        description="Customer email"
    )
    phone: str | None = None
    city: str


llm = ChatOpenAI(
    model='gpt-4.1-mini',
    temperature=0
)

parser = PydanticOutputParser(
    pydantic_object=Customer
)

format_instructions = parser.get_format_instructions()

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a customer information extraction assistant.

        Extract customer information from the provided text.

        Return only information supported by the input.
        Do not invent missing values.

        {format_instructions}
        """
    ),
    (
        "human",
        "Customer information: {customer_text}"
    )
])

formatted_prompt = prompt.invoke({
    "format_instructions": format_instructions,
    "customer_text": """
    My name is Ali Khan.
    I am 25 years old.
    My cell phone contact is 03222222222
    My email is ali@example.com.
    I belongs to Lahore
    """
})

response = llm.invoke(formatted_prompt)

result = parser.invoke(response)

print(result)