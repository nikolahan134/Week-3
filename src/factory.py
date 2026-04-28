
from src.providers.openAiProvider import OpenAiProvider
from src.providers.llamaProvider import LlamaProvider


def get_provider(name:str):
    if name == "openai":
        return OpenAiProvider()
    elif name == "llama":
        return LlamaProvider()
    else:
        raise ValueError(f"Unknown provider: {name}")