import json
import pydantic
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from chromadb import PersistentClient
from tqdm import tqdm
# from litellm import completion
import numpy as np
from sklearn.manifold import TSNE

# import plotly.graph_objects as go

MODEL = "llama 3.2:latest"
DB_NAME = "chunksV2.db"

docs_path=Path(__file__).resolve().parent.parent.parent / "rag_documents" / "docs"
EMBEDDING_MODEL = "text-embedding-3-large"
openai = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")

class Result(BaseModel):
    page_content: str
    metadata: dict

class Chunk(BaseModel):
    headline: str = Field(description="A short headline for that chunk")
    summary: str = Field(description = "A short summary")
    original_text: str = Field(description= "Original text of chunk")

    def as_result(self, document):
        metadata = {"source": document["source"], "type": document["type"]}
        return Result(page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text,metadata=metadata)

class Chunks(BaseModel):
    chunks: list[Chunk]

def read_documents():
    documents = []

    files = docs_path.glob("*")

    data = {}
    manifest_path = docs_path.parent / "manifest.json"
    try:
        with open(manifest_path, "r", encoding= "UTF-8") as manifest_file:
            data = json.load(manifest_file)
    except FileNotFoundError:
        print("Manifest file not found!")
    except json.JSONDecodeError:
        print("Manifest file not a valid json")

    manifest_filename = {
        item["filename"]: item
        for item in data["documents"]
    }

    for file in files:
        with open(file, "r", encoding="UTF-8") as f:
            print("sss", file.name)
            match = manifest_filename.get('docs/' + file.name)
            if match:
                documents.append({"type": match["category"], "file": f.name, "text": f.read()})
            else:
                documents.append({"type": match["unknown"], "file": f.name, "text": f.read()})

    print(f"Loaded {len(documents)} documents")
    return documents

read_documents()
