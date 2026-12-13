import streamlit as st
import sys
import html
import re
import base64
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
def get_engine(_version: int = 3) -> RagEngine:
    return RagEngine()


def clean_for_speech(text: str) -> str:
    """Strip markdown, symbols, URLs, and emojis so speech sounds natural and human."""
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"[*_`~#>|•●▪◦]+", " ", text)
    text = re.sub(r"(^|\s)[-—–]+(\s|$)", " ", text)
    # Remove emojis and pictographs
    text = re.sub(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]", "", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def detect_meddie_expression(user_text: str, reply_text: str = "") -> str:
    """Pick Meddie's facial expression based on Dr. Kallu's tone and conversation."""
    u = (user_text or "").lower()
    if any(w in u for w in ["stupid", "idiot", "useless", "bad bot", "shut up", "hate you", "worst", "annoying", "scold"]):
        return "sad"
    if any(w in u for w in ["wrong", "incorrect", "actually", "no meddie", "check again", "you missed", "correct it", "not right"]):
        return "curious"
    if any(w in u for w in ["omg", "really?!", "shocking", "unbelievable", "seriously?!"]):
        return "surprised"
    if any(w in u for w in ["thank", "thanks", "thank you", "appreciate", "you helped", "good job", "great job"]):
        return "happy"
    if any(w in u for w in ["love you", "sweet", "bestie", "miss you", "care", "proud"]):
        return "loving"
    if any(w in u for w in ["yay", "passed", "aced", "wow", "amazing", "awesome"]):
        return "excited"
    if any(w in u for w in ["why", "how", "explain", "difference", "what is"]):
        return "confident"
    return "happy"


@st.cache_data(show_spinner=False)
def get_sprite_b64(expression: str) -> str:
    """Load transparent PNG sprite for the given expression as base64."""
    expr_path = root_dir / "assets" / "expressions" / f"{expression}.png"
    if not expr_path.exists():
        expr_path = root_dir / "assets" / "expressions" / "happy.png"
    if expr_path.exists():
        return base64.b64encode(expr_path.read_bytes()).decode("utf-8")
    return ""


engine = get_engine(3)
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
    voice_gender = st.selectbox(
        "🎙️ Meddie Voice",
        ["Female (Warm & Caring)", "Male (Calm & Gentle)"],
        index=0,
    )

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

# ================= TALKING ROBO MODE (PURE VOICE, EXPRESSIVE SPRITES) =================
elif st.session_state.get("talking_mode"):
    import json as _json
    import streamlit.components.v1 as components

    expr_placeholder = st.empty()

    def render_meddie_stage(expression: str, subtitle: str, talking: bool = False):
        b64 = get_sprite_b64(expression)
        anim_class = "meddie-talking" if talking else "meddie-floating"
        ring_html = '<div class="voice-ring"></div>' if talking else ""
        expr_placeholder.markdown(f"""
        <style>
            @keyframes floatIdle {{
                0%, 100% {{ transform: translateY(0px); }}
                50% {{ transform: translateY(-10px); }}
            }}
            @keyframes talkBounce {{
                0%, 100% {{ transform: translateY(0px) scale(1); }}
                25% {{ transform: translateY(-6px) scale(1.03); }}
                50% {{ transform: translateY(0px) scale(0.99); }}
                75% {{ transform: translateY(-4px) scale(1.02); }}
            }}
            @keyframes pulseRing {{
                0% {{ transform: scale(0.92); opacity: 0.75; }}
                70% {{ transform: scale(1.18); opacity: 0; }}
                100% {{ transform: scale(1.18); opacity: 0; }}
            }}
            .meddie-stage {{
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                padding: 20px 16px 10px 16px;
                text-align: center;
            }}
            .meddie-avatar-wrap {{
                position: relative;
                width: 210px;
                height: 210px;
                display: flex;
                align-items: center;
                justify-content: center;
            }}
            .voice-ring {{
                position: absolute;
                width: 195px;
                height: 195px;
                border-radius: 50%;
                border: 3px solid rgba(168, 85, 247, 0.75);
                box-shadow: 0 0 28px rgba(168, 85, 247, 0.6);
                animation: pulseRing 1.4s infinite ease-out;
            }}
            .meddie-floating {{
                width: 190px;
                animation: floatIdle 3s ease-in-out infinite;
                filter: drop-shadow(0 12px 24px rgba(124, 58, 237, 0.45));
            }}
            .meddie-talking {{
                width: 195px;
                animation: talkBounce 0.65s ease-in-out infinite;
                filter: drop-shadow(0 12px 30px rgba(168, 85, 247, 0.75));
            }}
        </style>
        <div class="meddie-stage">
            <div class="meddie-avatar-wrap">
                {ring_html}
                <img src="data:image/png;base64,{b64}" class="{anim_class}" alt="Meddie {expression}"/>
            </div>
            <h3 style="color:#FFFFFF; margin:8px 0 4px 0;">🥼 Meddie • {expression.title()}</h3>
            <p style="color:#C4B5FD; font-size:0.95rem; margin:0;">{subtitle}</p>
        </div>
        """, unsafe_allow_html=True)

    current_expr = st.session_state.get("meddie_expression", "happy")
    render_meddie_stage(current_expr, "Tap the mic below and talk to me, Dr. Kallu!", talking=False)

    # Native mic input (focused listening -> curious thinking -> expressive reply)
    audio_val = st.audio_input("🎙️ Tap mic to speak to Meddie, Dr. Kallu")
    if audio_val is not None:
        audio_bytes = audio_val.getvalue()
        audio_hash = hash(audio_bytes)
        if st.session_state.get("last_audio_hash") != audio_hash:
            st.session_state.last_audio_hash = audio_hash
            render_meddie_stage("focused", "🎧 Listening carefully to your voice, Dr. Kallu...", talking=False)
            try:
                spoken_text = engine.transcribe_audio(audio_bytes)
            except Exception as err:
                spoken_text = None
                render_meddie_stage("sad", "Oops, I couldn't hear that clearly.", talking=False)
                st.error(f"Voice error: {err}")

            if spoken_text:
                render_meddie_stage("curious", f"🤔 Thinking about: “{html.escape(spoken_text)}”", talking=False)
                messages = current_session.get("messages", [])
                messages.append({"role": "user", "content": spoken_text})
                retrieved_docs = engine.retrieve(query=spoken_text, top_k=4)
                full_response = ""
                try:
                    for token in engine.generate_answer_stream(
                        query=spoken_text,
                        context_docs=retrieved_docs,
                        chat_history=messages[:-1],
                        model_name=selected_model,
                        temperature=0.4,
                        voice_mode=True,
                    ):
                        full_response += token
                except Exception as err:
                    full_response = f"Hey Dr. Kallu, I had a small hiccup: {err}"

                reply_expr = detect_meddie_expression(spoken_text, full_response)
                st.session_state.meddie_expression = reply_expr
                messages.append({"role": "assistant", "content": full_response, "sources": retrieved_docs})
                save_session(st.session_state.current_session_id, current_session.get("title", "Talking Consultation"), messages)
                st.session_state.last_spoken_reply = full_response
                render_meddie_stage(reply_expr, "🔊 Speaking to Dr. Kallu...", talking=True)

    raw_reply = st.session_state.pop(
        "last_spoken_reply",
        "Hello Dr. Kallu! I am Meddie, your white coat study buddy. Tap the mic and ask me anything!",
    )
    speech_text = clean_for_speech(raw_reply)
    is_female = voice_gender.startswith("Female")
    safe_speech = _json.dumps(speech_text[:1400])
    is_female_js = "true" if is_female else "false"

    components.html(
        f"""
        <div id="voice-status" style="text-align:center; color:#A78BFA; font-family:sans-serif; font-size:14px;">
            🔊 Meddie is speaking...
        </div>
        <script>
            const statusEl = document.getElementById('voice-status');
            function speakMeddie(text) {{
                if (!('speechSynthesis' in window)) return;
                window.speechSynthesis.cancel();
                const utter = new SpeechSynthesisUtterance(text);
                utter.lang = 'en-IN';
                const voices = window.speechSynthesis.getVoices();
                const wantFemale = {is_female_js};

                const indianVoices = voices.filter(v =>
                    v.lang === 'en-IN' || v.lang.startsWith('en_IN') || v.name.toLowerCase().includes('india')
                );
                const pool = indianVoices.length > 0 ? indianVoices : voices.filter(v => v.lang.startsWith('en'));

                let chosen = null;
                if (wantFemale) {{
                    chosen = pool.find(v => /female|heera|neerja|veena|samantha|zira|karen|google/i.test(v.name));
                    utter.pitch = 1.12;
                    utter.rate = 0.98;
                }} else {{
                    chosen = pool.find(v => /male|ravi|prabhat|daniel|david|alex|hemant/i.test(v.name) && !/female/i.test(v.name));
                    utter.pitch = 0.88;
                    utter.rate = 0.93;
                }}
                if (!chosen && pool.length > 0) chosen = pool[0];
                if (chosen) utter.voice = chosen;

                utter.onstart = () => {{ statusEl.innerText = "🔊 Meddie is speaking..."; }};
                utter.onend = () => {{ statusEl.innerText = "🎙️ Ready! Tap the mic whenever you want to reply, Dr. Kallu."; }};
                window.speechSynthesis.speak(utter);
            }}

            if ('speechSynthesis' in window) {{
                if (window.speechSynthesis.getVoices().length === 0) {{
                    window.speechSynthesis.onvoiceschanged = () => speakMeddie({safe_speech});
                }} else {{
                    speakMeddie({safe_speech});
                }}
            }}
        </script>
        """,
        height=35,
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
