
from llm import LLM

print("Starting LLM test...", flush=True)

model = LLM()

context = """
Python is a programming language.
It is widely used in artificial intelligence,
data science and automation.
"""

question = "What is Python used for?"

answer = model.generate_answer(question, context)

print("\nGenerated Answer:")
print(answer)
