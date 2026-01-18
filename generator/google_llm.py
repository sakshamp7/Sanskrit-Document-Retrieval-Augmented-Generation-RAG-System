from google import genai
import os

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

def generate_answer(context, question):
    prompt = f"""
You are a Sanskrit RAG Assistant.

Context:
{context}

Question:
{question}

Answer in:
1) Sanskrit
2) Hindi
3) English
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text
