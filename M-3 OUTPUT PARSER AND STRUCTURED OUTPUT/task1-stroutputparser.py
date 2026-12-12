from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    model='gpt-4.1-mini',
    temperature=0.3
)

prompt = ChatPromptTemplate([
    (
        "system",
        "You are a professional python instrucutor. Explain the given topic with given difficulty."
    ),
    (
        "human",
        """
        topic: {topic} 
        difficulty: {difficulty}
        """
    )
])

parser = StrOutputParser()

input = prompt.invoke({
    "topic":"Generator",
    "difficulty":"Hard"
})

response =  llm.invoke(input)

result = parser.invoke(response)

print(result)