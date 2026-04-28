from typing import Generator


class BaseProvider:
    def generate(self, prompt: str, streaming: bool) -> str | Generator[str, None, None]:
        raise NotImplementedError("Subclasses must implement this method")