
from typing import Generator
from openai import OpenAI
from src.providers.base import BaseProvider, EXPERTISE

class LlamaProvider(BaseProvider):
    def __init__(self):
        self.client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
    
    def generate(self, messages: list, systemPrompt: str = "general") -> str:
        response = self.client.chat.completions.create(model="llama3.2:latest", messages=[
                {"role": "system", "content": EXPERTISE[systemPrompt]},
                *messages
            ])
        return response.choices[0].message.content


    def generate_stream(self, messages: list, systemPrompt: str = "general"):
        response = self.client.chat.completions.create(
            model="llama3.2:latest",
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