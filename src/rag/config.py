import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
PDF_DIR = DATA_DIR / "pdf"
TEXT_DIR = DATA_DIR / "text_files"

DEFAULT_COLLECTION = "pdf_documents"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Hugging Face & Groq Models
DEFAULT_HF_MODEL = "Qwen/Qwen2.5-72B-Instruct"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_LLM_MODEL = DEFAULT_HF_MODEL

HF_MODELS = [
    "Qwen/Qwen2.5-72B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
]

GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
]

AVAILABLE_MODELS = HF_MODELS + GROQ_MODELS


def _get_secret(key: str) -> str | None:
    """Read from environment first, then Streamlit secrets if available."""
    val = os.getenv(key)
    if val:
        return val.strip()
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return None


def get_hf_token() -> str | None:
    """Retrieve Hugging Face API token from env or Streamlit secrets."""
    return _get_secret("HF_TOKEN") or _get_secret("HUGGINGFACEHUB_API_TOKEN")


def get_groq_api_key() -> str | None:
    """Retrieve Groq API key from env or Streamlit secrets."""
    return _get_secret("GROQ_API_KEY") or _get_secret("GROK_API_KEY")
