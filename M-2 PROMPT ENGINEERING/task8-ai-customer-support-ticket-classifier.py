from langchain_core.prompts import (
    PromptTemplate,
    FewShotPromptTemplate
)
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

examples = [
    {
        "customer_message": "The application crashes every time I try to upload a PDF document. I have tried multiple times, but the issue persists.",
        "product_name": "DocuFlow",
        "customer_context": "Business customer using the application daily.",
        "category": "Technical",
        "priority": "High",
        "sentiment": "Negative",
        "explanation": "The customer is experiencing a recurring application crash that prevents document uploads.",
        "department": "Technical Support"
    },
    {
        "customer_message": "I was charged twice for my monthly subscription. Please check my payment history and refund the duplicate transaction.",
        "product_name": "CloudDesk",
        "customer_context": "Existing premium subscriber.",
        "category": "Billing",
        "priority": "High",
        "sentiment": "Negative",
        "explanation": "The customer reports a duplicate subscription charge and requests a refund.",
        "department": "Billing Support"
    },
    {
        "customer_message": "I cannot log into my account. The password reset email never arrives, even after requesting it several times.",
        "product_name": "TaskFlow",
        "customer_context": "Registered customer for six months.",
        "category": "Account",
        "priority": "High",
        "sentiment": "Negative",
        "explanation": "The customer cannot access their account because password recovery is not working.",
        "department": "Account Support"
    },
    {
        "customer_message": "It would be great if you could introduce dark mode. Working with the application at night is difficult with the current bright interface.",
        "product_name": "ProjectHub",
        "customer_context": "Active individual user.",
        "category": "Feature Request",
        "priority": "Low",
        "sentiment": "Positive",
        "explanation": "The customer suggests adding dark mode to improve the application's nighttime usability.",
        "department": "Product Management"
    },
    {
        "customer_message": "Our entire team cannot access the dashboard. We have an important client presentation in 30 minutes. Please resolve this immediately.",
        "product_name": "AnalyticsPro",
        "customer_context": "Enterprise customer with 50 team members.",
        "category": "Technical",
        "priority": "Critical",
        "sentiment": "Negative",
        "explanation": "A complete dashboard outage is affecting an enterprise team during an urgent business activity.",
        "department": "Technical Support"
    },
    {
        "customer_message": "Could you explain how to upgrade my current subscription to the business plan? I would also like to know the additional monthly charges.",
        "product_name": "CloudDesk",
        "customer_context": "Currently using the basic subscription.",
        "category": "Billing",
        "priority": "Low",
        "sentiment": "Neutral",
        "explanation": "The customer is requesting information about subscription upgrades and pricing.",
        "department": "Billing Support"
    },
    {
        "customer_message": "I received a notification that my account has been suspended, but I have not violated any policies. Please investigate this issue.",
        "product_name": "SecureVault",
        "customer_context": "Long-term customer with an active subscription.",
        "category": "Account",
        "priority": "Critical",
        "sentiment": "Negative",
        "explanation": "The customer's account has been unexpectedly suspended, preventing access to the service.",
        "department": "Account Support"
    },
    {
        "customer_message": "I really like your latest update! It would be even better if we could export reports directly to Excel instead of downloading CSV files.",
        "product_name": "AnalyticsPro",
        "customer_context": "Premium subscriber.",
        "category": "Feature Request",
        "priority": "Medium",
        "sentiment": "Positive",
        "explanation": "The customer appreciates the latest update and suggests adding direct Excel export functionality.",
        "department": "Product Management"
    },
    {
        "customer_message": "The API integration has stopped responding, and all our automated order processing workflows are failing. This is affecting our daily operations.",
        "product_name": "CommerceSync",
        "customer_context": "Enterprise customer processing hundreds of orders daily.",
        "category": "Technical",
        "priority": "Critical",
        "sentiment": "Negative",
        "explanation": "A production API failure is disrupting business-critical automated order processing.",
        "department": "Technical Support"
    },
    {
        "customer_message": "Thank you for resolving my previous issue. Everything is working perfectly now. I appreciate your team's quick response.",
        "product_name": "TaskFlow",
        "customer_context": "Existing customer who recently contacted support.",
        "category": "Technical",
        "priority": "Low",
        "sentiment": "Positive",
        "explanation": "The customer confirms that the previously reported technical issue has been resolved.",
        "department": "Technical Support"
    }
]

example_prompt = PromptTemplate(
    input_variables=[
        "customer_message",
        "product_name",
        "customer_context",
        "category",
        "priority",
        "sentiment",
        "explanation",
        "department"
    ],
    template="""
        Customer Message: {customer_message}
        Product Name: {product_name}
        Customer Context: {customer_context}

        Classification:
        Category: {category}
        Priority: {priority}
        Sentiment: {sentiment}
        Explanation: {explanation}
        Recommended Department: {department}
    """
)

prompt_prefix = """
You are an AI customer support ticket classification system
for a SaaS company.

Your task is to analyze customer support tickets and classify
them based on the provided examples.

Follow these classification rules:

1. Category:
   - Technical
   - Billing
   - Account
   - Feature Request

2. Priority:
   - Low: Minor issue or general inquiry.
   - Medium: Moderate inconvenience with limited impact.
   - High: Significant issue affecting customer operations.
   - Critical: Severe outage, security concern, or business-critical disruption.

3. Sentiment:
   - Positive
   - Neutral
   - Negative

4. Explanation:
   Provide a short explanation for your classification.

5. Recommended Department:
   - Technical Support
   - Billing Support
   - Account Support
   - Product Management

Study the following labeled examples and use their classification
patterns to classify new customer tickets.

Do not invent information that is not present in the ticket
or customer context.
"""
prompt_suffix = """
Now classify the following incoming customer support ticket.

Customer Message: {customer_message}
Product Name: {product_name}
Customer Context: {customer_context}

Provide your classification using this exact structure:

Category:
Priority:
Sentiment:
Explanation:
Recommended Department:
"""

few_shot_prompt_template = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix=prompt_prefix,
    suffix=prompt_suffix,
    input_variables=[
        "customer_message",
        "product_name",
        "customer_context"
    ],
)

final_prompt = few_shot_prompt_template.invoke({
    "customer_message": "I cannot process payments through your checkout system. All transactions are failing.",
    "product_name": "CommerceSync",
    "customer_context": "Enterprise customer processing 500 orders daily."
})

llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
        max_completion_tokens=1500
    )

result = llm.invoke(final_prompt)
print(result.content)