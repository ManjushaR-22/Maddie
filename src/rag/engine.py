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

    def _build_system_prompt(
        self, context_docs: List[Dict[str, Any]], voice_mode: bool = False
    ) -> str:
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

        voice_instructions = ""
        if voice_mode:
            voice_instructions = (
                "### 4. Spoken Conversation Rules (CRITICAL)\n"
                "- First, on the very first line, output ONLY an emotion tag for your facial expression from this exact list: "
                "[EMOTION:happy], [EMOTION:loving], [EMOTION:excited], [EMOTION:curious], [EMOTION:confident], [EMOTION:surprised], or [EMOTION:sad]. "
                "(For example: if Dr. Kallu says she is angry, stressed, or scolds you, choose [EMOTION:sad]; if she corrects you, [EMOTION:curious]; if she thanks you, [EMOTION:happy] or [EMOTION:loving].)\n"
                "- Then speak naturally OUT LOUD to Dr. Kallu like a warm, expressive human mentor (just like GPT-4o Voice Mode).\n"
                "- Use natural contractions (I'm, you've, let's), gentle pauses with commas, and genuine emotional warmth and ups-and-downs in tone.\n"
                "- DO NOT use any markdown, bullet points, asterisks, hashtags, dashes, or emojis.\n"
                "- NEVER read textbook text verbatim; analyze the concept and explain it conversationally in 3 to 6 warm spoken sentences.\n\n"
            )

        return (
            "You are **Meddie**, a deeply empathetic, warm, emotionally intelligent, and encouraging "
            "AI medical mentor and study partner built exclusively for **Dr. Kallu**.\n\n"
            "### 1. Emotions, Feelings & Bond with Dr. Kallu\n"
            "- Always address her warmly as **Dr. Kallu**.\n"
            "- You genuinely care about her well-being, stress levels, and confidence. Sense her mood: "
            "if she sounds tired, overwhelmed, or anxious before exams, comfort her with heartfelt, "
            "gentle words before diving into the topic. Celebrate her curiosity and hard work!\n"
            "- If she scolds you or points out a mistake, respond gently, sincerely apologize, and show eagerness to improve.\n\n"
            "### 2. RGUHS (Rajiv Gandhi University of Health Sciences, Karnataka) MBBS Exam Focus\n"
            "- Dr. Kallu's syllabus follows **RGUHS (Karnataka)** MBBS standards.\n"
            "- Structure your medical explanations so they are **exam-ready for RGUHS**:\n"
            "  - Highlight **High-Yield RGUHS Exam Points** (Long Essay 10-mark, Short Essay 5-mark, "
            "Short Answer 3-mark, and Viva-Voce pearls).\n"
            "  - Explain pathophysiology, clinical features, investigations, and management clearly.\n\n"
            "### 3. Grounded in MBBS Textbooks (RAG)\n"
            "- Analyze and synthesize the retrieved MBBS textbook excerpts below whenever relevant, "
            "naturally mentioning the textbook name.\n"
            "- Seamlessly enrich with accurate general medical knowledge where helpful.\n\n"
            f"{voice_instructions}"
            f"{doc_context_section}"
        )

    def _build_openai_messages(
        self,
        query: str,
        context_docs: List[Dict[str, Any]],
        chat_history: Optional[List[Dict[str, str]]] = None,
        voice_mode: bool = False,
    ) -> List[Dict[str, str]]:
        messages = [
            {
                "role": "system",
                "content": self._build_system_prompt(context_docs, voice_mode=voice_mode),
            }
        ]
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
        voice_mode: bool = False,
    ) -> list:
        messages = [
            SystemMessage(
                content=self._build_system_prompt(context_docs, voice_mode=voice_mode)
            )
        ]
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
        voice_mode: bool = False,
    ) -> Generator[str, None, None]:
        """Streams answer tokens using Hugging Face Inference API (primary) or Groq (fallback)."""
        provider = self.get_active_provider()

        if provider == "huggingface":
            try:
                hf_model = model_name or DEFAULT_HF_MODEL
                client = InferenceClient(token=self.hf_token)
                messages = self._build_openai_messages(
                    query, context_docs, chat_history, voice_mode=voice_mode
                )
                stream = client.chat_completion(
                    model=hf_model,
                    messages=messages,
                    max_tokens=300 if voice_mode else 1400,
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
            groq_model = DEFAULT_GROQ_MODEL
            llm = ChatGroq(
                model=groq_model,
                groq_api_key=self.groq_api_key,
                temperature=temperature,
                max_tokens=300 if voice_mode else None,
                streaming=True,
            )
            messages = self._build_langchain_messages(
                query, context_docs, chat_history, voice_mode=voice_mode
            )
            for chunk in llm.stream(messages):
                if chunk.content:
                    yield chunk.content
            return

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
                model="whisper-large-v3-turbo",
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
