import dspy
import os
from dotenv import load_dotenv

load_dotenv()

LLM_API_KEY = os.getenv('GEMINI_API_KEY')
SAMPLE_MODEL = "gemini/gemini-2.5-flash-lite"

dspy.configure(
    lm=dspy.LM(SAMPLE_MODEL,api_key=LLM_API_KEY)
)

qa=dspy.ChainOfThought('question -> answer')
response=qa(
    question="If a train travels 60 km in 1 hour, how far will it travel in 3.5 hours"
)

print("Answer: ", response.answer)
print("Reasoning: ", response.reasoning)

dspy.inspect_history(n=1)