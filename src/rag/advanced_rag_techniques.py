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
import os
import importlib
# import plotly.graph_objects as go

MODEL_OLLAMA = "llama3.2:latest"
MODEL_GPT = "gpt-4.1-nano"
DB_NAME = "chunksV2.db"
AVERAGE_CHUNK_SIZE = 100
COLLECTION_NAME = "docs"
EMBEDDING_MODEL = "text-embedding-3-large"
RETRIEVAL_K = 10

docs_path=Path(__file__).resolve().parent.parent.parent / "rag_documents" / "docs"

load_dotenv(override=True)
ollama_client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class Result(BaseModel):
    page_content: str
    metadata: dict

class Chunk(BaseModel):
    headline: str = Field(description="A short headline for that chunk")
    summary: str = Field(description = "A short summary")
    original_text: str = Field(description= "Original text of chunk")

    def as_result(self, document):
        metadata = {
            "source": document["filename"],
            "doc_id": document["doc_id"],
            "doc_type": document["doc_type"],
            "filename": document["filename"],
            "title": document["title"],
        }

        return Result(
            page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text,
            metadata=metadata
        )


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
            match = manifest_filename.get('docs/' + file.name)

            if match:
                documents.append({"doc_id": match["id"], "doc_type": match["category"], "filename": f.name, "title":match["title"], "text": f.read()})
            else:
                documents.append({"doc_id": "unknown", "doc_type": "unknown", "filename": f.name, "title":"unknown", "text": f.read()})


    print(f"Loaded {len(documents)} documents")
    return documents




def make_prompt(document):
    how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1
    return f"""
        You take a document and you split the document into overlapping chunks for a KnowledgeBase.

        The document is from the shared drive of a company called Insurellm.
        The document is of type: {document["doc_type"]}
        The document has been retrieved from: {document["filename"]}

        A chatbot will use these chunks to answer questions about the company.
        You should divide up the document as you see fit, being sure that the entire document is returned in the chunks - don't leave anything out.
        This document should probably be split into {how_many} chunks, but you can have more or less as appropriate.
        There should be overlap between the chunks as appropriate; typically about 25% overlap or about 50 words, so you have the same text in multiple chunks for best retrieval results.

        For each chunk, you should provide a headline, a summary, and the original text of the chunk.
        Together your chunks should represent the entire document with overlap.

        Here is the document:

        {document["text"]}

        Respond with the chunks.
        """

def make_user_message(document):
    return [{"role":"user", "content": make_prompt(document)}]

## We will use local model (llama 3.2L3b) to split document into chunks
def split_single_document_into_chunks(document):
    message = make_user_message(document)
    result = ollama_client.beta.chat.completions.parse(model=MODEL_OLLAMA, messages=message, response_format=Chunks)

    doc_chunks = result.choices[0].message.parsed.chunks
    return [chunk.as_result(document)  for chunk in doc_chunks] 

def split_all_document_into_chunks(documents:list):
    chunks = []
    for document in tqdm(documents):
        chunks.extend(split_single_document_into_chunks(document))
    return chunks

def create_embeddings(chunks):
    chroma = PersistentClient(path=DB_NAME)
    if COLLECTION_NAME in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(COLLECTION_NAME)

    texts = [chunk.page_content for chunk in chunks]
    emb = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts).data
    vectors = [e.embedding for e in emb]

    collection = chroma.get_or_create_collection(COLLECTION_NAME)

    ids = [str(i) for i in range(len(chunks))]
    metas = [chunk.metadata for chunk in chunks]

    collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)
    print(f"Vectorstore created with {collection.count()} documents")


def rebuild_vectorstore():
    documents = read_documents()
    chunks = split_all_document_into_chunks(documents)
    print(f"Documents split to {len(chunks)} chunks")
    create_embeddings(chunks)

if __name__ == "__main__":
    rebuild_vectorstore()
    
###Lest reorder chunks that we get back from chroma
class RankOrder(BaseModel):
    order: list[int] = Field(
        description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number"
    )

def get_chunks_and_rerank(question):
    query = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=[question]).data[0].embedding
    chroma = PersistentClient(path=DB_NAME)

    collection = chroma.get_collection(COLLECTION_NAME)
    results = collection.query(query_embeddings=[query], n_results=RETRIEVAL_K)

    chunks = []
    for result in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append(Result(page_content=result[0], metadata=result[1]))

    system_prompt = """
        You are a document re-ranker.
        You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
        The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
        You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
        Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
        """
    user_prompt = f"The user has asked the following question:\n\n{question}\n\nOrder all the chunks of text by relevance to the question, from most relevant to least relevant. Include all the chunk ids you are provided with, reranked.\n\n"
    user_prompt += "Here are the chunks:\n\n"
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    response = ollama_client.beta.chat.completions.parse(model=MODEL_OLLAMA, messages=messages, response_format=RankOrder)
    try:
        order = response.choices[0].message.parsed.order
    except Exception:
        return chunks

    safe_order = []
    seen = set()

    for i in order:
        try:
            i = int(i)
        except Exception:
            continue

        # Model should return 1-based chunk IDs: 1, 2, 3...
        if 1 <= i <= len(chunks) and i not in seen:
            safe_order.append(i)
            seen.add(i)

    reranked = [chunks[i - 1] for i in safe_order]

    # Add any missing chunks at the end, preserving original retrieval order
    for idx, chunk in enumerate(chunks, start=1):
        if idx not in seen:
            reranked.append(chunk)

    return reranked
###We will rewrite user question to better sute our database
def rewrite_query(question):
    question = str(question or "").strip()

    if not question:
        return ""

    system_prompt = """
        You rewrite user questions into short search queries for a knowledge base.
        Return only the rewritten search query.
        Do not explain.
        """

    user_prompt = f"""
        Original question:
        {question}

        Rewrite it as a very short, specific search query.
        Keep important codes, names, numbers, and phrases.
        """

    try:
        response = ollama_client.chat.completions.create(
            model=MODEL_OLLAMA,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )

        rewritten = response.choices[0].message.content
        rewritten = str(rewritten or "").strip()

        if not rewritten:
            return question

        return rewritten

    except Exception:
        return question

def unique_doc_ids_in_order(retrieved_docs):
    seen = set()
    doc_ids = []

    for doc in retrieved_docs:
        doc_id = doc.metadata.get("doc_id")

        if not doc_id or doc_id == "unknown":
            continue

        if doc_id not in seen:
            seen.add(doc_id)
            doc_ids.append(doc_id)

    return doc_ids

def answer_question(query: str, top_k: int = 10, metadata=None):
    improved_query = rewrite_query(query)
    chunks = get_chunks_and_rerank(improved_query)

    chunks = chunks[:top_k]

    context = "\n\n".join(doc.page_content for doc in chunks)
    SYSTEM_PROMPT_TEMPLATE = """
    You are a knowledgeable, friendly assistant.
    You are chatting with a user and trying to answer questions.
    If relevant, use the given context to answer any question.
    If you don't know the answer, say so.
    Context:
    {context}
    """

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)

    response = ollama_client.chat.completions.create(model=MODEL_OLLAMA, messages=[{"role":"system", "content": system_prompt}, {"role": "user", "content": query}])

    return {
        "answer": response.choices[0].message.content,
        "retrieved_doc_ids": unique_doc_ids_in_order(chunks),
        "contexts": [
            doc.page_content
            for doc in chunks
        ],
        "raw_metadata": [
            doc.metadata
            for doc in chunks
        ],
    }