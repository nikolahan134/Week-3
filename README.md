# RAG Evaluation Setup

## Short Review

This project has two RAG implementations that can be tested with the same Gradio dashboard:

```bash
rag_eval_live_gradio_dashboard.py
```

The dashboard runs the selected `answer_question` function, tests it against evaluation queries, and shows retrieval metrics, failed cases, and debugging details.

---

## Option 1: Basic RAG

In rag_eval_live_gradio_dashboard.py use:

```python
from basic_rag_with_langchain import answer_question
RAG_FUNCTION = answer_question
```

Then run:

```bash
python rag_eval_live_gradio_dashboard.py
```

This version uses the `all-mpnet-base-v2` embedding model.

---

## Option 2: Advanced RAG

In rag_eval_live_gradio_dashboard.py use:

```python
from advanced_rag_techniques import answer_question
RAG_FUNCTION = answer_question
```

This version uses a locally running Ollama model, for example:

```text
llama3.2:latest
```

It uses the local model for:

- chunking documents
- rewriting the query
- reranking retrieved chunks

---
This version uses the `text-embedding-3-large` embedding model.

## How to Use the Advanced Version

First create the vector database:

```bash
python advanced_rag_techniques.py
```

Then run the dashboard:

```bash
python rag_eval_live_gradio_dashboard.py
```

In the Gradio UI, click:

```text
Run evaluation using RAG_FUNCTION
```

---

#CHAT AND TRANSCRIBE

## How to Use
```bash
python main.py
```

Changing the RUN_CHAT and RUN_TRANSCRIBE variables inside main.py and setting one of them to True and the other to False, starts the gradio UI for chat or transcribes provided audio file(that is on Serban), respectively.

# Important Note

## Switching Between Versions

Only keep one import active in `rag_eval_live_gradio_dashboard.py`.

For basic RAG:

```python
from basic_rag_with_langchain import answer_question
RAG_FUNCTION = answer_question
```

For advanced RAG:

```python
from advanced_rag_techniques import answer_question
RAG_FUNCTION = answer_question
```

## In the project root you need to add .env file and set OPENAI_API_KEY property with apropriate value so all funciton using openai models will work
## Database (chunksV2.db) is already created, you dont need to run advanced_rag_techniques.py, unless you change files in docs folder, embedding model or database. 
## RAG evaluation has also produces .jsonl files with results