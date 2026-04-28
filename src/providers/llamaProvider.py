
from typing import Generator
from openai import OpenAI
from src.providers.base import BaseProvider


class LlamaProvider(BaseProvider):
    def __init__(self):
        self.client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
    
    def generate(self, prompt: str, streaming: bool = False) -> str | Generator[str, None, None]:
        response = self.client.chat.completions.create(model="llama3.2:latest", messages=[{"role":"system", "content":"you are a helpful asistant"},
        {"role":"user","content":prompt}], stream=streaming)
        return response.choices[0].message.content


    def generate_stream(self, prompt: str) -> Generator[str, None, None]:
        response = self.client.chat.completions.create(
            model="llama3.2:latest",
            messages=[
                {"role": "system", "content": "you are a helpful assistant"},
                {"role": "user", "content": prompt}
            ],
            stream=True
        )

        res = ""
        for chunk in response:
            content = chunk.choices[0].delta.content or ""
            res += content
            yield res