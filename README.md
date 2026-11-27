# Fusion RAG

Part of a four-step RAG series. Combines keyword search and semantic search so a question can match on exact terms or on meaning.

```mermaid
flowchart LR
    P[PDF upload] --> C[Chunks]
    C --> B[BM25 keyword retriever<br/>k=2]
    C --> F[FAISS vector retriever<br/>k=2]
    Q[Question] --> B & F
    B --> E[EnsembleRetriever<br/>merged results]
    F --> E
    E --> L[Groq LLM] --> A[Answer]
```

## How it works

1. PDF chunks feed two retrievers: BM25 (keyword) and FAISS with `all-MiniLM-L6-v2` embeddings (semantic).
2. LangChain's `EnsembleRetriever` merges the two result lists.
3. The merged context goes to a Groq-hosted Llama 3 model through a `RetrievalQA` chain.

Useful when documents mix exact identifiers (codes, names, numbers) that embeddings blur with prose that keyword search misses.

| Repo | What changes |
| --- | --- |
| [Simple RAG](https://github.com/2007Sachin/Simple_RAG) | Baseline: one retriever, one pass |
| [Self-RAG](https://github.com/2007Sachin/Self-RAG) | Prompt-level relevance self-check |
| **Fusion-RAG** | Keyword (BM25) and vector retrieval combined |
| [Corrective-RAG](https://github.com/2007Sachin/Corrective-RAG) | Relevance check, query rewrite and re-retrieval loop |

## Tech stack

Streamlit · LangChain · FAISS · BM25 · sentence-transformers · Groq

## Run locally

```bash
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key" > .env   # read by config.py
streamlit run app.py
```

`config.py` also sets `MODEL_NAME` (Groq model, currently `llama3-8b-8192`) and `EMBEDDING_MODEL_NAME` (`sentence-transformers/all-MiniLM-L6-v2`). The key is read from the environment, so it never needs to be written into the code.
