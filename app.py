"""
app.py  ─  Streamlit Mental Health Support Chatbot
===================================================
Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st
from pathlib import Path

# ── Page configuration (must be first Streamlit call) ─────────────────────────
st.set_page_config(
    page_title="Tranquil — Mental Health Companion",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Imports ────────────────────────────────────────────────────────────────────
from chatbot import MentalHealthChatbot
from config import CRISIS_RESOURCES, EMOTION_LABELS, MODEL_DIR

# ══════════════════════════════════════════════════════════════════════════════
#  Global CSS — soft, organic, deeply calming palette
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Lora:ital,wght@0,400;0,500;1,400&family=DM+Sans:wght@300;400;500&display=swap');

    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        background-color: #F7F4EF;
        color: #2D2A26;
    }

    /* ── Hide default header ── */
    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }
    .block-container { padding-top: 1.5rem; max-width: 900px; }

    /* ── Hero title ── */
    .hero-title {
        font-family: 'Lora', serif;
        font-size: 2.2rem;
        font-weight: 500;
        color: #3D6B5E;
        letter-spacing: -0.5px;
        margin-bottom: 0;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #7A8C87;
        margin-top: 0.2rem;
        margin-bottom: 1.5rem;
    }

    /* ── Chat bubbles ── */
    .chat-wrap { display: flex; flex-direction: column; gap: 0.9rem; margin-bottom: 1rem; }

    .bubble-user {
        align-self: flex-end;
        background: #3D6B5E;
        color: #F7F4EF;
        border-radius: 18px 18px 4px 18px;
        padding: 0.75rem 1.1rem;
        max-width: 78%;
        font-size: 0.95rem;
        line-height: 1.55;
        box-shadow: 0 2px 8px rgba(61,107,94,0.18);
    }

    .bubble-bot {
        align-self: flex-start;
        background: #FFFFFF;
        color: #2D2A26;
        border-radius: 18px 18px 18px 4px;
        padding: 0.85rem 1.2rem;
        max-width: 80%;
        font-size: 0.95rem;
        line-height: 1.6;
        border: 1px solid #E8E2DA;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }

    .bubble-bot .emotion-tag {
        font-size: 0.75rem;
        color: #8FA89E;
        margin-bottom: 0.4rem;
        display: block;
    }

    /* ── Crisis banner ── */
    .crisis-banner {
        background: #FFF3F0;
        border-left: 4px solid #D95F5F;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
        line-height: 1.6;
    }
    .crisis-banner b { color: #C0392B; }

    /* ── Input area ── */
    .stTextArea textarea {
        border-radius: 12px !important;
        border: 1.5px solid #C9DED9 !important;
        background: #FDFCFA !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.95rem !important;
        padding: 0.75rem !important;
        resize: none !important;
    }
    .stTextArea textarea:focus {
        border-color: #3D6B5E !important;
        box-shadow: 0 0 0 3px rgba(61,107,94,0.12) !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: #3D6B5E !important;
        color: #F7F4EF !important;
        border: none !important;
        border-radius: 10px !important;
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 500 !important;
        padding: 0.5rem 1.5rem !important;
        transition: background 0.2s;
    }
    .stButton > button:hover {
        background: #2E5247 !important;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: #EEF4F2 !important;
        border-right: 1px solid #D8EAE5 !important;
    }
    .sidebar-section {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #E2EDE9;
    }
    .sidebar-section h4 {
        font-family: 'Lora', serif;
        color: #3D6B5E;
        margin-top: 0;
        font-size: 1rem;
    }
    .resource-item {
        font-size: 0.85rem;
        color: #4A6B63;
        padding: 0.25rem 0;
        border-bottom: 1px solid #EDF2F0;
    }

    /* ── Divider ── */
    hr { border-color: #E8E2DA; }

    /* ── Scrollable chat area ── */
    .chat-container {
        height: 460px;
        overflow-y: auto;
        padding: 1rem;
        background: #FAFAF8;
        border-radius: 16px;
        border: 1px solid #E8E2DA;
        margin-bottom: 1rem;
    }

    /* ── Breathing animation orb ── */
    @keyframes breathe {
        0%, 100% { transform: scale(1);   opacity: 0.7; }
        50%       { transform: scale(1.12); opacity: 1;   }
    }
    .breathe-orb {
        width: 14px; height: 14px;
        background: #3D6B5E;
        border-radius: 50%;
        display: inline-block;
        animation: breathe 3.5s ease-in-out infinite;
        margin-right: 6px;
        vertical-align: middle;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
#  Session state
# ══════════════════════════════════════════════════════════════════════════════
if "chatbot" not in st.session_state:
    with st.spinner("Loading model …"):
        st.session_state.chatbot = MentalHealthChatbot(model_path=MODEL_DIR)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "emotion_counts" not in st.session_state:
    st.session_state.emotion_counts: dict[str, int] = {}


# ══════════════════════════════════════════════════════════════════════════════
#  Sidebar
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        '<div class="sidebar-section">'
        '<h4>🌿 Tranquil</h4>'
        '<p style="font-size:0.83rem;color:#7A8C87;margin:0;">'
        "A safe space to talk, breathe, and be heard. "
        "This is a support companion — not a replacement for professional care."
        "</p></div>",
        unsafe_allow_html=True,
    )

    # ── Emotion log ──────────────────────────────────────────────────────────
    if st.session_state.emotion_counts:
        st.markdown('<div class="sidebar-section"><h4>📊 Emotions This Session</h4>', unsafe_allow_html=True)
        for emo, count in sorted(st.session_state.emotion_counts.items(), key=lambda x: -x[1]):
            label = EMOTION_LABELS.get(emo, emo)
            bar   = "▓" * count
            st.markdown(f'<div class="resource-item">{label} &nbsp; <code>{bar}</code></div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Crisis resources ──────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section"><h4>🆘 Crisis Resources</h4>', unsafe_allow_html=True)
    for name, contact in CRISIS_RESOURCES.items():
        if contact.startswith("http"):
            st.markdown(f'<div class="resource-item"><b>{name}</b><br><a href="{contact}" target="_blank" style="color:#3D6B5E;">{contact}</a></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="resource-item"><b>{name}</b><br>{contact}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Breathing exercise ────────────────────────────────────────────────────
    with st.expander("🫁  Quick Breathing Exercise"):
        st.markdown(
            "**4-7-8 Breathing**\n\n"
            "1. Inhale through your nose for **4 seconds**\n"
            "2. Hold for **7 seconds**\n"
            "3. Exhale slowly for **8 seconds**\n\n"
            "_Repeat 3–4 times._  \nThis activates your parasympathetic nervous system."
        )

    # ── Settings ──────────────────────────────────────────────────────────────
    with st.expander("⚙️  Settings"):
        temp = st.slider("Response creativity", 0.5, 1.2, 0.85, step=0.05,
                         help="Higher = more varied; lower = more focused")
        st.session_state.chatbot._pipe.model.config.temperature = temp

        if st.button("🗑️  Clear conversation"):
            st.session_state.messages = []
            st.session_state.emotion_counts = {}
            st.session_state.chatbot.reset()
            st.rerun()

    st.markdown(
        '<p style="font-size:0.75rem;color:#B0BEB9;text-align:center;margin-top:1.5rem;">'
        "Responses are AI-generated and not professional medical advice."
        "</p>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Main chat interface
# ══════════════════════════════════════════════════════════════════════════════
col_title, _ = st.columns([3, 1])
with col_title:
    st.markdown(
        '<h1 class="hero-title">🌿 Tranquil</h1>'
        '<p class="hero-sub">Your compassionate mental wellness companion — here to listen, not judge.</p>',
        unsafe_allow_html=True,
    )

# ── Render chat history ────────────────────────────────────────────────────────
chat_html = '<div class="chat-wrap">'

if not st.session_state.messages:
    chat_html += (
        '<div class="bubble-bot">'
        '<span class="emotion-tag">🌿 Tranquil</span>'
        "Hello, I'm glad you're here. This is a safe, judgment-free space. "
        "You can share anything that's on your mind — how are you feeling today?"
        "</div>"
    )

for msg in st.session_state.messages:
    if msg["role"] == "user":
        chat_html += f'<div class="bubble-user">{msg["content"]}</div>'
    else:
        emo_label = EMOTION_LABELS.get(msg.get("emotion", ""), "")
        emo_tag   = f'<span class="emotion-tag">{emo_label}</span>' if emo_label else ""
        chat_html += (
            f'<div class="bubble-bot">{emo_tag}{msg["content"]}</div>'
        )
        if msg.get("is_crisis"):
            lines = ["🆘 <b>You're not alone — please reach out:</b><br>"]
            for name, contact in CRISIS_RESOURCES.items():
                if contact.startswith("http"):
                    lines.append(f"• {name}: <a href='{contact}' target='_blank'>{contact}</a><br>")
                else:
                    lines.append(f"• {name}: <b>{contact}</b><br>")
            chat_html += f'<div class="crisis-banner">{"".join(lines)}</div>'

chat_html += "</div>"
st.markdown(f'<div class="chat-container">{chat_html}</div>', unsafe_allow_html=True)

# ── Input row ──────────────────────────────────────────────────────────────────
col_input, col_btn = st.columns([5, 1])
with col_input:
    user_input = st.text_area(
        label="",
        placeholder="Share what's on your mind …  (Shift+Enter for new line)",
        key="user_input",
        height=80,
        label_visibility="collapsed",
    )
with col_btn:
    st.write("")  # spacing
    send = st.button("Send →", use_container_width=True)

# Mood chip shortcuts
st.markdown(
    "<p style='font-size:0.8rem;color:#8FA89E;margin-bottom:0.3rem;'>Quick starters:</p>",
    unsafe_allow_html=True,
)
chips = st.columns(5)
chip_labels = [
    ("😰 Anxious", "I'm feeling really anxious today and can't seem to calm down."),
    ("😢 Sad", "I've been feeling really sad and I don't know why."),
    ("😤 Overwhelmed", "I'm overwhelmed with everything in my life right now."),
    ("😴 Exhausted", "I'm emotionally exhausted and have no energy left."),
    ("🫂 Lonely", "I feel really lonely and disconnected from everyone."),
]
for i, (label, prefill) in enumerate(chip_labels):
    with chips[i]:
        if st.button(label, key=f"chip_{i}"):
            user_input = prefill
            send = True


# ── Message processing ─────────────────────────────────────────────────────────
def process_message(text: str):
    if not text.strip():
        return
    resp = st.session_state.chatbot.chat(text)

    st.session_state.messages.append({"role": "user", "content": text})
    st.session_state.messages.append({
        "role":      "assistant",
        "content":   resp.text,
        "emotion":   resp.emotion_detected,
        "is_crisis": resp.is_crisis,
    })

    # Track emotion
    emo = resp.emotion_detected or "neutral"
    st.session_state.emotion_counts[emo] = st.session_state.emotion_counts.get(emo, 0) + 1
    st.rerun()


if send and user_input:
    process_message(user_input)

# ── Keyboard shortcut hint ────────────────────────────────────────────────────
st.markdown(
    "<p style='font-size:0.78rem;color:#B0BEB9;text-align:right;margin-top:-0.5rem;'>"
    "Press <kbd>Send →</kbd> or click a chip above to begin."
    "</p>",
    unsafe_allow_html=True,
)
