
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

def task():
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.7,
        max_completion_tokens=1500
    )

    base_prompt = PromptTemplate(
        template="""
        You are a professional technical interviewer and senior software engineer with extensive experience evaluating software developers.
        Your task is to generate a technical interview questionnaire based on the candidate's technical background and the specified interview requirements.

        ### Candidate & Interview Information

        - Programming Language: `{programming_language}`
        - Developer Experience Level: `{experience_level}`
        - Interview Difficulty: `{difficulty}`
        - Number of Questions: `{num_questions}`
        - Technical Subject: `{technical_subject}`

        ### Instructions

        1. Generate exactly `{num_questions}` technical interview questions.
        2. Ensure all questions are relevant to the specified programming language and technical subject.
        3. Adjust question complexity according to the developer's experience level and interview difficulty.
        4. Start with fundamental concepts and gradually progress toward more challenging concepts.
        5. Include practical, real-world scenarios wherever relevant.
        6. Avoid duplicate, ambiguous, or overly generic questions.
        7. Focus on evaluating technical understanding, problem-solving abilities, and practical implementation knowledge.
        8. Do not ask questions outside the specified technical subject.

        ### Expected Output Format

        For each question, provide:

        **Question [Number]:**
        - Question: The interview question.
        - Difficulty: Easy / Medium / Hard.
        - Expected Answer: A concise explanation of the key concepts expected from the candidate.
        - Evaluation Criteria: What the interviewer should look for in the candidate's response.

        ### Final Requirement

        Generate a professional, well-structured technical interview questionnaire that accurately reflects all the provided requirements.
        """
    )

    partial_prompt  = base_prompt.partial(
        num_questions="5 questions", 
    )

    inputs = {
        "programming_language": "Python",
        "experience_level": "Intermediate",
        "difficulty": "Advanced",
        "technical_subject": "FastAPI and REST APIs"
    }

    full_prompt = partial_prompt.invoke(inputs)

    response = llm.invoke(full_prompt)

    print(response.content)

if __name__ == "__main__":
    task()
