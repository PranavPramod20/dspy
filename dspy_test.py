import dspy
import os
from dotenv import load_dotenv

load_dotenv()

LLM_API_KEY = os.getenv('GEMINI_API_KEY')
SAMPLE_MODEL = "gemini/gemini-2.5-flash-lite"

# SAMPLE models:
# gemini/gemini-3-flash-preview
# gemini/gemini-2.5-flash-lite

# Define the Signature
class GenerateQueries(dspy.Signature):
    """Generate 3 search queries from a question."""
    question = dspy.InputField()
    queries = dspy.OutputField(desc="3 useful search queries")

# Define the Pipeline
class MyPipeline(dspy.Module):
    def __init__(self):
        self.generate = dspy.Predict(GenerateQueries)

    def forward(self, question):
        return self.generate(question=question)

# Configure the LLM
dspy.configure(
    lm=dspy.LM(SAMPLE_MODEL,api_key=LLM_API_KEY)
)

# Create training examples
trainset = [
    dspy.Example(
        question="What is AI?",
        queries=[
            "artificial intelligence definition",
            "history of AI",
            "applications of AI"
        ]
    ).with_inputs("question"),

    dspy.Example(
        question="Benefits of exercise",
        queries=[
            "health benefits of exercise",
            "importance of physical activity",
            "why exercise is good"
        ]
    ).with_inputs("question"),
]

# Create pipeline
pipeline = MyPipeline()

# Compile (optimize prompts using examples)
teleprompter = dspy.teleprompt.BootstrapFewShot()
compiled_pipeline = teleprompter.compile(pipeline, trainset=trainset)

# User asks a question
result = compiled_pipeline(question="What is DSPy?")

# Prints LLM response
print("Generated Queries:", result.queries)

# Shows the prompt sent to the LLM
dspy.inspect_history(n=1)