import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class LLM:
    def __init__(self):
        print("Loading language model...", flush=True)

        self.model_name = "google/flan-t5-small"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.model.eval()

        print("Language model loaded successfully!", flush=True)

   
    def generate_answer(self, question, context):
        prompt = f"""
Use the following information to answer the question.
Give a short and clear answer.

Information:
{context}

Question: {question}
Answer:
"""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False
            )

        return self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )
