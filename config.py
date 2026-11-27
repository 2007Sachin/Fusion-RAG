import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Groq API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")  # set in your shell or a local .env, never in this file
MODEL_NAME = "llama3-8b-8192"

# Embedding Model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
