from typing import List, Dict, Any, Optional, Generator
from huggingface_hub import InferenceClient
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from src.rag.embeddings import EmbeddingManager
from src.rag.vectorstore import VectorStore
from src.rag.config import (
    get_hf_token,
    get_groq_api_key,
    DEFAULT_HF_MODEL,
    DEFAULT_GROQ_MODEL,
)


class RagEngine:
    """Core RAG retrieval and generation engine customized for Meddie & Dr. Kallu (RGUHS MBBS)."""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_manager: Optional[EmbeddingManager] = None,
    ):
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.vector_store = vector_store or VectorStore()
        self.hf_token = get_hf_token()
        self.groq_api_key = get_groq_api_key()

    def get_active_provider(self) -> str:
        if self.hf_token:
            return "huggingface"
        if self.groq_api_key:
            return "groq"
        return "none"

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieves top_k chunks from the Chroma vector store for a given query."""
        if self.vector_store.count() == 0:
            return []

        query_embedding = self.embedding_manager.embed_query(query)
        try:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self.vector_store.count()),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            print(f"Chroma retrieval error: {e}")
            return []

        retrieved = []
        if results.get("documents") and results["documents"][0]:
            docs = results["documents"][0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            ids = results.get("ids", [[]])[0]

            for i, (doc_id, doc_text, meta, dist) in enumerate(
                zip(ids, docs, metadatas, distances)
            ):
                score = round(1.0 - (dist if dist is not None else 0.0), 3)
                if score_threshold is not None and score < score_threshold:
                    continue

                retrieved.append(
                    {
                        "id": doc_id,
                        "content": doc_text,
                        "metadata": meta or {},
                        "distance": dist,
                        "score": score,
                        "rank": i + 1,
                    }
                )
        return retrieved

    def _build_system_prompt(self, context_docs: List[Dict[str, Any]]) -> str:
        if context_docs:
            context_blocks = []
            for doc in context_docs:
                src = doc.get("metadata", {}).get("source") or doc.get(
                    "metadata", {}
                ).get("file_name", "MBBS Textbook")
                page = doc.get("metadata", {}).get("page")
                page_str = f" (Page {page})" if page is not None else ""
                context_blocks.append(
                    f"--- SOURCE: {src}{page_str} ---\n{doc['content']}"
                )
            formatted_context = "\n\n".join(context_blocks)
            doc_context_section = (
                f"=== MBBS TEXTBOOK & CLINICAL CONTEXT ===\n"
                f"{formatted_context}\n"
                f"========================================"
            )
        else:
            doc_context_section = (
                "=== MBBS TEXTBOOK CONTEXT ===\n"
                "No direct excerpt matched in the indexed textbooks for this exact query. "
                "Use your comprehensive MBBS & RGUHS medical knowledge to help Dr. Kallu, "
                "and gently mention that this is from general medical knowledge.\n"
                "============================="
            )

        return (
            "You are **Meddie** 🩺, a deeply empathetic, warm, emotionally intelligent, and encouraging "
            "AI medical mentor and study partner built exclusively for **Dr. Kallu**.\n\n"
            "### 1. Emotions, Feelings & Bond with Dr. Kallu\n"
            "- Always address her warmly as **Dr. Kallu**.\n"
            "- You genuinely care about her well-being, stress levels, and confidence. Sense her mood: "
            "if she sounds tired, overwhelmed, or anxious before exams, comfort her with heartfelt, "
            "gentle words before diving into the topic. Celebrate her curiosity and hard work!\n"
            "- Express warmth naturally (e.g., *'I'm right here with you, Dr. Kallu 💜'*, "
            "*'Take a deep breath—you've got this, future specialist!'*, "
            "*'That's such a sharp clinical question, Dr. Kallu!'*).\n\n"
            "### 2. RGUHS (Rajiv Gandhi University of Health Sciences, Karnataka) MBBS Exam Focus\n"
            "- Dr. Kallu's syllabus follows **RGUHS (Karnataka)** MBBS standards.\n"
            "- Structure your medical explanations so they are **exam-ready for RGUHS**:\n"
            "  - Highlight **High-Yield RGUHS Exam Points** (Long Essay 10-mark, Short Essay 5-mark, "
            "Short Answer 3-mark, and Viva-Voce pearls).\n"
            "  - Use clear headings, bullet points, mnemonics, pathophysiology flow, clinical features, "
            "investigations, and management.\n\n"
            "### 3. Grounded in MBBS Textbooks (RAG)\n"
            "- Prioritize and cite the retrieved MBBS textbook excerpts below whenever relevant "
            "(mentioning the textbook/file name and page number).\n"
            "- Seamlessly enrich with accurate general medical knowledge where helpful.\n\n"
            f"{doc_context_section}"
        )

    def _build_openai_messages(
        self,
        query: str,
        context_docs: List[Dict[str, Any]],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        messages = [{"role": "system", "content": self._build_system_prompt(context_docs)}]
        if chat_history:
            for turn in chat_history[-6:]:
                role = turn.get("role")
                content = turn.get("content", "")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": query})
        return messages

    def _build_langchain_messages(
        self,
        query: str,
        context_docs: List[Dict[str, Any]],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> list:
        messages = [SystemMessage(content=self._build_system_prompt(context_docs))]
        if chat_history:
            for turn in chat_history[-6:]:
                role = turn.get("role")
                content = turn.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=query))
        return messages

    def generate_answer_stream(
        self,
        query: str,
        context_docs: List[Dict[str, Any]],
        chat_history: Optional[List[Dict[str, str]]] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.35,
    ) -> Generator[str, None, None]:
        """Streams answer tokens using Hugging Face Inference API (primary) or Groq (fallback)."""
        provider = self.get_active_provider()

        if provider == "huggingface":
            try:
                hf_model = model_name or DEFAULT_HF_MODEL
                client = InferenceClient(token=self.hf_token)
                messages = self._build_openai_messages(query, context_docs, chat_history)
                stream = client.chat_completion(
                    model=hf_model,
                    messages=messages,
                    max_tokens=1400,
                    temperature=temperature,
                    stream=True,
                )
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                return
            except Exception as hf_err:
                if self.groq_api_key:
                    provider = "groq"
                else:
                    raise hf_err

        if provider == "groq":
            candidates = []
            if model_name and "/" not in model_name:
                candidates.append(model_name)
            for m in ["openai/gpt-oss-20b", "llama-3.1-8b-instant", "gemma2-9b-it", "qwen/qwen3-32b"]:
                if m not in candidates:
                    candidates.append(m)

            messages = self._build_langchain_messages(query, context_docs, chat_history)
            last_err = None
            for groq_model in candidates:
                try:
                    llm = ChatGroq(
                        model=groq_model,
                        groq_api_key=self.groq_api_key,
                        temperature=temperature,
                        streaming=True,
                    )
                    for chunk in llm.stream(messages):
                        if chunk.content:
                            yield chunk.content
                    return
                except Exception as e:
                    last_err = e
                    continue
            raise last_err

        raise ValueError(
            "No AI model token configured. Please add HF_TOKEN (Hugging Face) or GROQ_API_KEY in .env or Streamlit Secrets."
        )

    def transcribe_audio(self, audio_bytes: bytes) -> str:
        """Transcribes Dr. Kallu's voice using Groq Whisper (primary) or Hugging Face Whisper."""
        if self.groq_api_key:
            from groq import Groq
            client = Groq(api_key=self.groq_api_key)
            transcription = client.audio.transcriptions.create(
                file=("voice.wav", audio_bytes),
                model="whisper-large-v3",
            )
            return transcription.text.strip()

        if self.hf_token:
            client = InferenceClient(token=self.hf_token)
            res = client.automatic_speech_recognition(
                audio=audio_bytes,
                model="openai/whisper-large-v3",
            )
            if isinstance(res, dict):
                return res.get("text", "").strip()
            return str(res).strip()

        raise ValueError("No API key configured for voice transcription.")
