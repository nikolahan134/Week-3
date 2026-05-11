import os
import json
from pathlib import Path
from tkinter.constants import S
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from openai import OpenAI
from pydantic import BaseModel
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import gradio as gr

load_dotenv(override=True)


knowledge_base = {}

# files = Path("./docs").glob("*")

# for file in files:
#     name = file.stem
#     with open(file, "r", encoding="utf-8") as f:
#         knowledge_base[name] = f.read()

# print(knowledge_base)

MODEL = "gpt-4.1-nano"
DB_NAME = 'chunks.db'

EMBEDDING_MODEL = "text-embedding-3-large"

BASE_DIR = Path(__file__).resolve().parent
manifest_path = BASE_DIR.parent.parent / "rag_documents" / "manifest.json"


# client  = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")

documents = []
data = {}
try:
    with open(manifest_path, "r") as file:
        data = json.load(file)
except FileNotFoundError:
    print("Manifest file not found!")
except json.JSONDecodeError:
    print("Manifest file not a valid json")

docs_path = BASE_DIR.parent.parent / "rag_documents" / "docs"

loader = DirectoryLoader(str(docs_path), glob="*", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
folder_docs=loader.load()

manifest_by_filename = {
    item["filename"]: item
    for item in data["documents"]
}


for doc in folder_docs:
    source_path = Path(doc.metadata["source"])
    file_name = source_path.name

    manifest_key = f"docs/{file_name}"
    match = manifest_by_filename.get(manifest_key)

    if match:
        doc.metadata["doc_id"] = match["id"]
        doc.metadata["doc_type"] = match["category"]
        doc.metadata["title"] = match["title"]
        doc.metadata["filename"] = match["filename"]
    else:
        doc.metadata["doc_id"] = "unknown"
        doc.metadata["doc_type"] = "unknown"
        doc.metadata["title"] = file_name
        doc.metadata["filename"] = manifest_key

    documents.append(doc)

print(f'loaded {len(documents)} documents')

# text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=30)

# text_splitter = CharacterTextSplitter(
#     separator="\n",
#     chunk_size=100,
#     chunk_overlap=20
# )

# markdown_splitter = MarkdownHeaderTextSplitter(
#     headers_to_split_on=[
#         ("#", "h1"),
#         ("##", "h2"),
#     ]
# )

# sections = markdown_splitter.split_text(text)

# recursive_splitter = RecursiveCharacterTextSplitter(
#     chunk_size=400,
#     chunk_overlap=50
# )


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)
chunks = text_splitter.split_documents(documents)

print(f"number of chunks: {len(chunks)}")

embeddings = HuggingFaceEmbeddings(model_name="all-mpnet-base-v2")

if os.path.exists(DB_NAME):
    Chroma(persist_directory=DB_NAME, embedding_function=embeddings).delete_collection()

vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=DB_NAME)
print(f"Vectorstore created with {vectorstore._collection.count()} documents")

collection = vectorstore._collection
sample_embedding = collection.get(limit=1, include=["embeddings"])["embeddings"][0]
dimensions = len(sample_embedding)
print(f"created vectorstore with {collection.count()} vectors and {dimensions} dimensions")

retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

llm = ChatOpenAI(temperature=0, model_name=MODEL)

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

SYSTEM_PROMPT_TEMPLATE = """
You are a knowledgeable, friendly assistant.
You are chatting with a user and trying to answer questions.
If relevant, use the given context to answer any question.
If you don't know the answer, say so.
Context:
{context}
"""
#
# CHAT VERSION
#
# def answer_question(question, history):
#     docs = retriver.invoke(question)
#     context = "\n\n".join(doc.page_content for doc in docs)
#     print("here is context")
#     print(context)
#     system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context = context)
#     response = llm.invoke([SystemMessage(system_prompt), HumanMessage(question)])
    
#     return {
#         "answer": response.content if hasattr(response, "content") else str(response),
#         "retrieved_doc_ids": unique_doc_ids_in_order(docs),
#         "contexts": [
#             doc.page_content
#             for doc in docs
#         ],
#         "raw_metadata": [
#             doc.metadata
#             for doc in docs
#         ],
#     }

# gr.ChatInterface(answer_question).launch()

def answer_question(query: str, top_k: int = 10, metadata=None):
    docs = retriever.invoke(query)

    docs = docs[:top_k]

    context = "\n\n".join(doc.page_content for doc in docs)

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=query),
    ])

    return {
        "answer": response.content if hasattr(response, "content") else str(response),
        "retrieved_doc_ids": unique_doc_ids_in_order(docs),
        "contexts": [
            doc.page_content
            for doc in docs
        ],
        "raw_metadata": [
            doc.metadata
            for doc in docs
        ],
    }