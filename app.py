import streamlit as st
import sys
import html
from pathlib import Path

# Ensure root directory is in sys.path
root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.rag.config import (
    DEFAULT_HF_MODEL,
    DEFAULT_GROQ_MODEL,
    HF_MODELS,
    GROQ_MODELS,
)
from src.rag.engine import RagEngine
from src.rag.chat_history import (
    load_all_sessions,
    save_session,
    create_new_session,
    delete_session,
)

# Configure Streamlit page
st.set_page_config(
    page_title="Meddie • Dr. Kallu's AI Medical Mentor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= DARK PURPLE REFERENCE UI + WHITE COAT FX CSS =================
st.markdown("""
<style>
    /* Hide Streamlit default menus, code-access toolbar & footer */
    #MainMenu {visibility: hidden !important;}
    footer {visibility: hidden !important;}
    [data-testid="stToolbarActions"] {display: none !important;}
    [data-testid="stDecoration"] {display: none !important;}
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        display: flex !important;
        visibility: visible !important;
        color: #C4B5FD !important;
    }

    /* Deep Dark Purple Background */
    .stApp {
        background: radial-gradient(circle at 50% 0%, #1E113A 0%, #0B0B14 55%, #07070D 100%);
        color: #F8FAFC;
    }

    .block-container {
        padding-top: 3.8rem;
        padding-bottom: 3rem;
        max-width: 960px;
    }

    /* White Coat FX: Crisp glowing clinical aura */
    @keyframes whitecoatPulse {
        0% { box-shadow: 0 0 12px rgba(255, 255, 255, 0.25), 0 0 28px rgba(139, 92, 246, 0.35); }
        50% { box-shadow: 0 0 22px rgba(255, 255, 255, 0.55), 0 0 42px rgba(168, 85, 247, 0.65); }
        100% { box-shadow: 0 0 12px rgba(255, 255, 255, 0.25), 0 0 28px rgba(139, 92, 246, 0.35); }
    }

    .whitecoat-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: linear-gradient(135deg, rgba(255,255,255,0.95), rgba(241,245,249,0.9));
        color: #1E1B4B;
        padding: 6px 16px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.3px;
        border: 1px solid rgba(255,255,255,0.8);
        animation: whitecoatPulse 3.2s infinite ease-in-out;
        margin-bottom: 10px;
    }

    /* Top Status Bar */
    .top-nav-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 18px;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(139, 92, 246, 0.25);
        border-radius: 16px;
        margin-bottom: 18px;
        backdrop-filter: blur(12px);
    }
    .online-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.82rem;
        color: #C4B5FD;
        font-weight: 600;
    }
    .online-dot {
        width: 8px;
        height: 8px;
        background-color: #34D399;
        border-radius: 50%;
        box-shadow: 0 0 8px #34D399;
    }

    /* Hero Greeting Card (Reference Home Screen) */
    .hero-card {
        background: linear-gradient(145deg, rgba(109, 40, 217, 0.28) 0%, rgba(17, 17, 31, 0.9) 100%);
        border: 1px solid rgba(167, 139, 250, 0.35);
        border-radius: 24px;
        padding: 28px 26px;
        margin-bottom: 22px;
        box-shadow: 0 12px 32px rgba(91, 33, 182, 0.25);
    }
    .hero-greeting {
        font-size: 1.05rem;
        color: #DDD6FE;
        margin-bottom: 4px;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0 0 10px 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #C4B5FD;
        margin: 0;
    }

    /* Quick Action Cards */
    .action-card-primary {
        background: linear-gradient(135deg, #5B21B6 0%, #7C3AED 100%);
        border-radius: 20px;
        padding: 20px;
        margin-bottom: 10px;
        color: white;
        border: 1px solid rgba(255,255,255,0.18);
        box-shadow: 0 8px 24px rgba(124, 58, 237, 0.35);
    }
    .action-card-secondary {
        background: linear-gradient(135deg, #7C3AED 0%, #A855F7 100%);
        border-radius: 20px;
        padding: 20px;
        margin-bottom: 10px;
        color: white;
        border: 1px solid rgba(255,255,255,0.18);
    }

    /* Chat Bubbles (Reference Chat Screen) */
    .user-container {
        display: flex;
        justify-content: flex-end;
        margin: 14px 0;
    }
    .user-bubble {
        background: #1E1E2E;
        border: 1px solid rgba(167, 139, 250, 0.25);
        color: #F8FAFC !important;
        padding: 14px 18px;
        border-radius: 18px 18px 4px 18px;
        max-width: 82%;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
        font-size: 0.96rem;
        line-height: 1.55;
        word-wrap: break-word;
    }
    .user-label {
        font-size: 0.76rem;
        font-weight: 700;
        color: #C4B5FD;
        margin-bottom: 5px;
    }

    .meddie-bubble {
        background: linear-gradient(135deg, #5B21B6 0%, #6D28D9 55%, #7C3AED 100%);
        color: #FFFFFF !important;
        padding: 16px 20px;
        border-radius: 18px 18px 18px 4px;
        box-shadow: 0 6px 20px rgba(109, 40, 217, 0.35);
        border: 1px solid rgba(255, 255, 255, 0.14);
        font-size: 0.96rem;
        line-height: 1.6;
        margin: 8px 0 14px 0;
    }

    /* Source citations */
    .source-card {
        border-left: 3px solid #A855F7;
        background-color: rgba(139, 92, 246, 0.1);
        padding: 10px 14px;
        margin: 6px 0;
        border-radius: 8px;
        font-size: 0.86rem;
        color: #E2E8F0;
    }
    .source-title {
        font-weight: 700;
        color: #DDD6FE;
        margin-bottom: 4px;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0E0E1A;
        border-right: 1px solid rgba(139, 92, 246, 0.2);
    }
    .stSidebar .stButton button {
        border-radius: 10px;
        text-align: left;
    }
</style>
""", unsafe_allow_html=True)

MOTIVATIONAL_QUOTES = [
    "“Every patient you heal tomorrow begins with the chapter you master today, Dr. Kallu.” 💜",
    "“Wear that white coat with pride, Dr. Kallu — you are built for medicine.” 🩺",
    "“RGUHS exams are just stepping stones. Breathe, trust your prep, and shine, Dr. Kallu!” ✨",
    "“Hard nights in MBBS create the sharpest clinicians. I'm always in your corner, Dr. Kallu!” 🌟",
]


@st.cache_resource(show_spinner=False)
def get_engine(_version: int = 2) -> RagEngine:
    return RagEngine()


engine = get_engine(2)
provider = engine.get_active_provider()

# Initialize session management
all_sessions = load_all_sessions()
if "current_session_id" not in st.session_state or st.session_state.current_session_id not in all_sessions:
    if all_sessions:
        st.session_state.current_session_id = next(iter(all_sessions))
    else:
        new_id, _ = create_new_session()
        st.session_state.current_session_id = new_id
        all_sessions = load_all_sessions()

if "view_mode" not in st.session_state:
    st.session_state.view_mode = "home"

if "talking_mode" not in st.session_state:
    st.session_state.talking_mode = False

if "whitecoat_fx" not in st.session_state:
    st.session_state.whitecoat_fx = True

current_session = all_sessions[st.session_state.current_session_id]

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("### 🩺 **Meddie AI**")
    st.caption("Personal AI Buddy for **Dr. Kallu** • RGUHS MBBS")

    col_nav1, col_nav2 = st.columns(2)
    with col_nav1:
        if st.button("🏠 Home", use_container_width=True):
            st.session_state.view_mode = "home"
            st.rerun()
    with col_nav2:
        if st.button("💬 Chat", use_container_width=True, type="primary"):
            st.session_state.view_mode = "chat"
            st.rerun()

    if st.button("➕ **New Consultation**", use_container_width=True):
        new_id, _ = create_new_session()
        st.session_state.current_session_id = new_id
        st.session_state.view_mode = "chat"
        st.rerun()

    st.markdown("---")
    st.session_state.whitecoat_fx = st.toggle("🥼 White Coat FX", value=st.session_state.whitecoat_fx)

    if provider == "huggingface":
        selected_model = st.selectbox("🤗 Hugging Face Model", HF_MODELS, index=0)
    elif provider == "groq":
        selected_model = st.selectbox("⚡ Groq Model", GROQ_MODELS, index=0)
    else:
        selected_model = DEFAULT_HF_MODEL
        st.warning("Add `HF_TOKEN` or `GROQ_API_KEY` in `.env` or Streamlit Secrets.")

    st.markdown("---")
    st.subheader("📜 **History**")
    for sess_id, sess_info in list(all_sessions.items()):
        col_sess, col_del = st.columns([0.82, 0.18])
        is_active = sess_id == st.session_state.current_session_id
        title = sess_info.get("title", "Case")
        button_label = f"📌 {title}" if is_active else f"💬 {title}"
        with col_sess:
            if st.button(button_label, key=f"sess_{sess_id}", use_container_width=True):
                st.session_state.current_session_id = sess_id
                st.session_state.view_mode = "chat"
                st.rerun()
        with col_del:
            if st.button("🗑️", key=f"del_{sess_id}", help="Delete chat"):
                delete_session(sess_id)
                all_sessions = load_all_sessions()
                if st.session_state.current_session_id == sess_id:
                    if all_sessions:
                        st.session_state.current_session_id = next(iter(all_sessions))
                    else:
                        new_id, _ = create_new_session()
                        st.session_state.current_session_id = new_id
                st.rerun()

    st.markdown("---")
    kb_count = engine.vector_store.count()
    st.caption(f"📚 MBBS Textbook Chunks: **{kb_count}**")
    st.caption("🎓 Syllabus: **RGUHS Karnataka**")

# ================= TOP BAR =================
whitecoat_html = (
    '<div class="whitecoat-badge">🥼 White Coat FX Active • Dr. Kallu</div>'
    if st.session_state.whitecoat_fx
    else ""
)
st.markdown(f"""
<div class="top-nav-bar">
    <div>
        <strong style="font-size:1.05rem; color:#FFFFFF;">🩺 Meddie</strong>
        <span style="color:#A78BFA; font-size:0.85rem; margin-left:8px;">RGUHS MBBS Mentor</span>
    </div>
    <div class="online-pill">
        <span class="online-dot"></span> Online for Dr. Kallu
    </div>
</div>
{whitecoat_html}
""", unsafe_allow_html=True)

# ================= HOME / DASHBOARD VIEW =================
if st.session_state.view_mode == "home":
    quote_index = hash(st.session_state.current_session_id) % len(MOTIVATIONAL_QUOTES)
    st.markdown(f"""
    <div class="hero-card">
        <div class="hero-greeting">Hi, Dr. Kallu 👋</div>
        <div class="hero-title">How may I help you today?</div>
        <p class="hero-sub">{MOTIVATIONAL_QUOTES[quote_index]}</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="action-card-primary">
            <h4>🤖 Talk with Meddie</h4>
            <p style="font-size:0.9rem; opacity:0.9;">Floating cute white-coat Meddie robo that speaks answers out loud for Dr. Kallu!</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Start Talking Robo →", key="go_talk", use_container_width=True, type="primary"):
            new_id, _ = create_new_session("Talking Consultation")
            st.session_state.current_session_id = new_id
            st.session_state.talking_mode = True
            st.session_state.view_mode = "chat"
            st.rerun()

    with c2:
        st.markdown("""
        <div class="action-card-secondary">
            <h4>💬 Normal Chat • RGUHS Prep</h4>
            <p style="font-size:0.9rem; opacity:0.9;">Classic text chat for 10-mark Long Essays, 5-mark Short Essays & Viva pearls.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Open Normal Chat →", key="go_chat", use_container_width=True):
            new_id, _ = create_new_session("RGUHS Study Chat")
            st.session_state.current_session_id = new_id
            st.session_state.talking_mode = False
            st.session_state.view_mode = "chat"
            st.rerun()

# ================= TALKING ROBO MODE (PURE VOICE, NO CHAT) =================
elif st.session_state.get("talking_mode"):
    import json as _json
    import streamlit.components.v1 as components

    # Check if browser sent a voice transcript via query params
    spoken_text = st.query_params.get("voice_q", None)
    if spoken_text:
        del st.query_params["voice_q"]
        messages = current_session.get("messages", [])
        messages.append({"role": "user", "content": spoken_text})
        with st.spinner("🧠 Meddie is thinking..."):
            retrieved_docs = engine.retrieve(query=spoken_text, top_k=4)
            full_response = ""
            try:
                for token in engine.generate_answer_stream(
                    query=spoken_text,
                    context_docs=retrieved_docs,
                    chat_history=messages[:-1],
                    model_name=selected_model,
                    temperature=0.35,
                ):
                    full_response += token
            except Exception as err:
                full_response = f"Hey Dr. Kallu, I had a small hiccup: {err}"
        messages.append({"role": "assistant", "content": full_response, "sources": retrieved_docs})
        save_session(st.session_state.current_session_id, current_session.get("title", "Talking Consultation"), messages)
        st.session_state.last_spoken_reply = full_response

    reply_to_speak = st.session_state.pop(
        "last_spoken_reply",
        "Hello Dr. Kallu! I am Meddie, your white-coat study buddy. How are you feeling today, and what would you like to revise?",
    )

    st.markdown("""
    <style>
        @keyframes floatRobo {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-14px); }
        }
        .pure-robo-center {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 36px 20px;
            text-align: center;
        }
        .pure-robo-float {
            animation: floatRobo 3s ease-in-out infinite;
            filter: drop-shadow(0 0 28px rgba(168, 85, 247, 0.55));
        }
    </style>
    <div class="pure-robo-center">
        <div class="pure-robo-float">
            <svg viewBox="0 0 120 120" width="170" height="170" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <linearGradient id="coatGrad2" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stop-color="#FFFFFF"/>
                        <stop offset="100%" stop-color="#E2E8F0"/>
                    </linearGradient>
                </defs>
                <rect x="26" y="14" width="68" height="46" rx="18" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="2"/>
                <rect x="33" y="22" width="54" height="30" rx="10" fill="#0F172A"/>
                <path d="M44 36 Q48 30 52 36" stroke="#38BDF8" stroke-width="3.5" fill="none" stroke-linecap="round"/>
                <path d="M68 36 Q72 30 76 36" stroke="#38BDF8" stroke-width="3.5" fill="none" stroke-linecap="round"/>
                <path d="M55 43 Q60 48 65 43" stroke="#38BDF8" stroke-width="3" fill="none" stroke-linecap="round"/>
                <rect x="19" y="30" width="7" height="14" rx="3.5" fill="#CBD5E1"/>
                <rect x="94" y="30" width="7" height="14" rx="3.5" fill="#CBD5E1"/>
                <path d="M32 64 C32 58 88 58 88 64 L94 104 C94 110 26 110 26 104 Z" fill="url(#coatGrad2)" stroke="#CBD5E1" stroke-width="2"/>
                <path d="M48 62 L60 82 L72 62" fill="none" stroke="#94A3B8" stroke-width="2"/>
                <path d="M43 62 C40 78 46 88 60 88 C74 88 80 78 77 62" fill="none" stroke="#7C3AED" stroke-width="3.5" stroke-linecap="round"/>
                <circle cx="60" cy="92" r="5" fill="#38BDF8" stroke="#7C3AED" stroke-width="2"/>
            </svg>
        </div>
        <h3 style="color:#FFFFFF; margin-top:14px;">🥼 Meddie White-Coat Robo</h3>
        <p style="color:#C4B5FD; font-size:0.95rem;">Speaking &amp; Listening to Dr. Kallu...</p>
    </div>
    """, unsafe_allow_html=True)

    safe_speech = _json.dumps(reply_to_speak[:1200])
    components.html(
        f"""
        <div id="voice-status" style="text-align:center; color:#A78BFA; font-family:sans-serif; font-size:14px;">
            🔊 Meddie is speaking...
        </div>
        <script>
            const statusEl = document.getElementById('voice-status');
            let silenceTimer = null;
            let finalTranscript = '';

            function submitVoice(text) {{
                if (!text.trim()) return;
                statusEl.innerText = "🧠 Analyzing: " + text;
                const url = new URL(window.parent.location.href);
                url.searchParams.set('voice_q', text.trim());
                window.parent.location.href = url.toString();
            }}

            function startListening() {{
                const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
                if (!SpeechRecognition) {{
                    statusEl.innerText = "🎤 Voice recognition works best in Chrome/Edge. Allow mic access when prompted.";
                    return;
                }}
                const recognition = new SpeechRecognition();
                recognition.lang = 'en-IN';
                recognition.continuous = true;
                recognition.interimResults = true;
                finalTranscript = '';
                statusEl.innerText = "🎙️ Listening to you, Dr. Kallu... Speak now!";

                recognition.onresult = (event) => {{
                    let interim = '';
                    for (let i = event.resultIndex; i < event.results.length; i++) {{
                        if (event.results[i].isFinal) {{
                            finalTranscript += event.results[i][0].transcript + ' ';
                        }} else {{
                            interim += event.results[i][0].transcript;
                        }}
                    }}
                    const combined = (finalTranscript + interim).trim();
                    if (combined) {{
                        statusEl.innerText = "🎙️ Hearing: " + combined;
                        clearTimeout(silenceTimer);
                        silenceTimer = setTimeout(() => {{
                            recognition.stop();
                            submitVoice(combined);
                        }}, 2200);
                    }}
                }};

                recognition.onerror = (e) => {{
                    if (e.error === 'not-allowed') {{
                        statusEl.innerText = "🎤 Please allow microphone access in your browser.";
                    }} else {{
                        setTimeout(startListening, 800);
                    }}
                }};

                recognition.onend = () => {{
                    if (!finalTranscript.trim()) {{
                        setTimeout(startListening, 600);
                    }}
                }};

                recognition.start();
            }}

            function speakIndian(text) {{
                if (!('speechSynthesis' in window)) {{
                    startListening();
                    return;
                }}
                window.speechSynthesis.cancel();
                const utter = new SpeechSynthesisUtterance(text);
                utter.lang = 'en-IN';
                const voices = window.speechSynthesis.getVoices();
                const indianVoice = voices.find(v => v.lang === 'en-IN' || v.lang.startsWith('en_IN') || v.name.toLowerCase().includes('india'));
                if (indianVoice) utter.voice = indianVoice;
                utter.rate = 1.0;
                utter.pitch = 1.05;
                utter.onend = () => {{ startListening(); }};
                window.speechSynthesis.speak(utter);
            }}

            if ('speechSynthesis' in window) {{
                if (window.speechSynthesis.getVoices().length === 0) {{
                    window.speechSynthesis.onvoiceschanged = () => speakIndian({safe_speech});
                }} else {{
                    speakIndian({safe_speech});
                }}
            }} else {{
                startListening();
            }}
        </script>
        """,
        height=45,
    )

# ================= CHAT VIEW =================
else:
    if st.session_state.get("talking_mode"):
        st.markdown("""
        <style>
            @keyframes floatRobo {
                0%, 100% { transform: translateY(0px); }
                50% { transform: translateY(-10px); }
            }
            .robo-stage {
                display: flex;
                align-items: center;
                gap: 18px;
                background: linear-gradient(135deg, rgba(109, 40, 217, 0.25), rgba(17, 17, 31, 0.85));
                border: 1px solid rgba(167, 139, 250, 0.4);
                border-radius: 20px;
                padding: 14px 20px;
                margin-bottom: 16px;
            }
            .robo-avatar {
                font-size: 2.8rem;
                animation: floatRobo 3s ease-in-out infinite;
                background: radial-gradient(circle, rgba(255,255,255,0.95) 0%, rgba(221,214,254,0.85) 100%);
                border-radius: 50%;
                width: 68px;
                height: 68px;
                display: flex;
                align-items: center;
                justify-content: center;
                box-shadow: 0 0 20px rgba(168, 85, 247, 0.6);
                flex-shrink: 0;
            }
        </style>
        <div class="robo-stage">
            <div class="robo-avatar" style="background:transparent; box-shadow:none; width:82px; height:82px;">
                <svg viewBox="0 0 120 120" width="82" height="82" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <linearGradient id="coatGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%" stop-color="#FFFFFF"/>
                            <stop offset="100%" stop-color="#E2E8F0"/>
                        </linearGradient>
                    </defs>
                    <!-- Head -->
                    <rect x="26" y="14" width="68" height="46" rx="18" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="2"/>
                    <rect x="33" y="22" width="54" height="30" rx="10" fill="#0F172A"/>
                    <!-- Cute glowing cyan eyes & smile -->
                    <path d="M44 36 Q48 30 52 36" stroke="#38BDF8" stroke-width="3.5" fill="none" stroke-linecap="round"/>
                    <path d="M68 36 Q72 30 76 36" stroke="#38BDF8" stroke-width="3.5" fill="none" stroke-linecap="round"/>
                    <path d="M55 43 Q60 48 65 43" stroke="#38BDF8" stroke-width="3" fill="none" stroke-linecap="round"/>
                    <!-- Ears -->
                    <rect x="19" y="30" width="7" height="14" rx="3.5" fill="#CBD5E1"/>
                    <rect x="94" y="30" width="7" height="14" rx="3.5" fill="#CBD5E1"/>
                    <!-- White Coat Body -->
                    <path d="M32 64 C32 58 88 58 88 64 L94 104 C94 110 26 110 26 104 Z" fill="url(#coatGrad)" stroke="#CBD5E1" stroke-width="2"/>
                    <!-- Coat Lapels -->
                    <path d="M48 62 L60 82 L72 62" fill="none" stroke="#94A3B8" stroke-width="2"/>
                    <!-- Stethoscope -->
                    <path d="M43 62 C40 78 46 88 60 88 C74 88 80 78 77 62" fill="none" stroke="#7C3AED" stroke-width="3.5" stroke-linecap="round"/>
                    <circle cx="60" cy="92" r="5" fill="#38BDF8" stroke="#7C3AED" stroke-width="2"/>
                </svg>
            </div>
            <div>
                <div style="font-weight:700; color:#FFFFFF; font-size:1.05rem;">🥼 Meddie White-Coat Robo • Hearing & Speaking</div>
                <div style="color:#C4B5FD; font-size:0.86rem;">Tap the mic below to talk to me, Dr. Kallu — I'll listen, analyze your MBBS textbooks, and speak back!</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    messages = current_session.get("messages", [])
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", "")
        sources = msg.get("sources", [])

        if role == "user":
            safe_content = html.escape(content).replace("\n", "<br>")
            st.markdown(f"""
            <div class="user-container">
                <div class="user-bubble">
                    <div class="user-label">Dr. Kallu 🥼</div>
                    <div>{safe_content}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            with st.chat_message("assistant", avatar="🩺"):
                st.markdown(f'<div class="meddie-bubble">{content}</div>', unsafe_allow_html=True)
                if sources:
                    with st.expander(f"📚 MBBS Textbook References ({len(sources)} sources)", expanded=False):
                        for s in sources:
                            meta = s.get("metadata", {})
                            src_name = meta.get("file_name") or meta.get("source", "MBBS Textbook")
                            page = meta.get("page")
                            page_str = f" • Page {page}" if page is not None else ""
                            st.markdown(f"""
                            <div class="source-card">
                                <div class="source-title">📄 {src_name}{page_str}</div>
                                <div>{html.escape(s.get('content', ''))}</div>
                            </div>
                            """, unsafe_allow_html=True)

    prefill = st.session_state.pop("prefill_prompt", None)
    prompt = None

    if st.session_state.get("talking_mode"):
        audio_val = st.audio_input("🎙️ Tap to speak to Meddie, Dr. Kallu...")
        if audio_val is not None:
            audio_bytes = audio_val.getvalue()
            audio_hash = hash(audio_bytes)
            if st.session_state.get("last_audio_hash") != audio_hash:
                st.session_state.last_audio_hash = audio_hash
                with st.spinner("🎧 Meddie is listening & understanding your voice..."):
                    try:
                        prompt = engine.transcribe_audio(audio_bytes)
                    except Exception as e:
                        st.error(f"Voice error: {e}")

    typed_prompt = st.chat_input("Ask Meddie about MBBS topics, RGUHS questions, or how you're feeling...")
    if not prompt:
        prompt = typed_prompt or prefill

    if prompt:
        messages.append({"role": "user", "content": prompt})
        safe_prompt = html.escape(prompt).replace("\n", "<br>")
        st.markdown(f"""
        <div class="user-container">
            <div class="user-bubble">
                <div class="user-label">Dr. Kallu 🥼</div>
                <div>{safe_prompt}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        with st.chat_message("assistant", avatar="🩺"):
            with st.spinner("Meddie is consulting your MBBS textbooks with care..."):
                retrieved_docs = engine.retrieve(query=prompt, top_k=4)

            response_placeholder = st.empty()
            full_response = ""

            try:
                stream_gen = engine.generate_answer_stream(
                    query=prompt,
                    context_docs=retrieved_docs,
                    chat_history=messages[:-1],
                    model_name=selected_model,
                    temperature=0.35,
                )
                for token in stream_gen:
                    full_response += token
                    response_placeholder.markdown(
                        f'<div class="meddie-bubble">{full_response}▌</div>',
                        unsafe_allow_html=True,
                    )
                response_placeholder.markdown(
                    f'<div class="meddie-bubble">{full_response}</div>',
                    unsafe_allow_html=True,
                )
            except Exception as err:
                full_response = (
                    f"Hey Dr. Kallu 💜 I hit a small technical hiccup: `{err}`. "
                    "Please check that `HF_TOKEN` or `GROQ_API_KEY` is set in your `.env` or Streamlit Secrets, and we'll get right back to studying!"
                )
                response_placeholder.error(full_response)

            if retrieved_docs:
                with st.expander(f"📚 MBBS Textbook References ({len(retrieved_docs)} sources)", expanded=False):
                    for s in retrieved_docs:
                        meta = s.get("metadata", {})
                        src_name = meta.get("file_name") or meta.get("source", "MBBS Textbook")
                        page = meta.get("page")
                        page_str = f" • Page {page}" if page is not None else ""
                        st.markdown(f"""
                        <div class="source-card">
                            <div class="source-title">📄 {src_name}{page_str}</div>
                            <div>{html.escape(s.get('content', ''))}</div>
                        </div>
                        """, unsafe_allow_html=True)

        messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": retrieved_docs,
        })
        save_session(
            st.session_state.current_session_id,
            current_session.get("title", "New Consultation"),
            messages,
        )

        if st.session_state.get("talking_mode") and full_response:
            import json as _json
            import streamlit.components.v1 as components
            safe_speech = _json.dumps(full_response[:1200])
            components.html(
                f"""
                <script>
                    if ('speechSynthesis' in window) {{
                        window.speechSynthesis.cancel();
                        const utter = new SpeechSynthesisUtterance({safe_speech});
                        utter.rate = 1.02;
                        utter.pitch = 1.08;
                        window.speechSynthesis.speak(utter);
                    }}
                </script>
                """,
                height=0,
            )
