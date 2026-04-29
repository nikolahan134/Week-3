import os
from typing import Generator
from openai import OpenAI
from .base import BaseProvider, EXPERTISE
from dotenv import load_dotenv

class OpenAiProvider(BaseProvider):
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def generate(self, messages: list, systemPrompt: str = "general") -> str:
        response = self.client.chat.completions.create(model="gpt-4.1-mini", messages=[
                {"role": "system", "content": EXPERTISE[systemPrompt]},
                *messages
            ])

        return response.choices[0].message.content

    def generate_stream(self, messages: list, systemPrompt: str = "general"):
        response = self.client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": EXPERTISE[systemPrompt]},
                *messages
            ],
            stream=True
        )

        res = ""
        for chunk in response:
            content = chunk.choices[0].delta.content or ""
            res += content
            yield res