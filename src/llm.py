import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to your .env file."
        )
    return genai.Client(api_key=api_key)


def generate_answer(question: str, context: str) -> str:
    client = get_gemini_client()

    prompt = f"""
You are DocuMind AI, an intelligent document assistant.

Answer the user's question using ONLY the information in the context below.
If the answer cannot be found in the context, say:
"I could not find the answer in the uploaded documents."

Do not invent facts or use outside knowledge.
Give a clear and concise answer.

CONTEXT:
--------------------
{context}
--------------------

USER QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=800,
        ),
    )

    return response.text or "The AI did not generate an answer."
