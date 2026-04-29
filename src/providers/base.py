from typing import Generator

EXPERTISE = {
    "general": "You are a helpful assistant",
    "dev": "You are a senior software engineer",
    "devops": "You are a DevOps expert"
}

class BaseProvider:
    def generate(self, messages: list, systemPrompt: str = "general") -> str:
        raise NotImplementedError("Subclasses must implement this method")

    def generate_stream(self, messages: list, systemPrompt: str = "general"):
        raise NotImplementedError("Subclasses must implement this method")