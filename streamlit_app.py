import streamlit as st
import requests

# -----------------------------
# Config
# -----------------------------
API_URL = "http://localhost:8000/chat"

st.set_page_config(
    page_title="AI Support Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Emotion + Intent AI Assistant")

# -----------------------------
# Session State (Chat Memory)
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# Display Chat History
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -----------------------------
# User Input
# -----------------------------
user_input = st.chat_input("Type your message...")

if user_input:
    # Show user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Call FastAPI
    try:
        response = requests.post(API_URL, json={"message": user_input})

        if response.status_code == 200:
            data = response.json()

            bot_reply = data["response"]
            intent = data["intent"]["label"]
            intent_score = data["intent"]["confidence"]

            emotion = data["emotion"]["label"]
            emotion_score = data["emotion"]["confidence"]

            full_response = f"""
**💬 Response:**  
{bot_reply}

---
**🧠 Intent:** {intent} ({intent_score:.2f})  
**❤️ Emotion:** {emotion} ({emotion_score:.2f})
"""

        else:
            full_response = "❌ API Error: Unable to get response"

    except Exception as e:
        full_response = f"❌ Connection Error: {e}"

    # Show bot message
    with st.chat_message("assistant"):
        st.markdown(full_response)

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response
    })
