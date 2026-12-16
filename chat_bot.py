import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "openai/gpt-oss-20b"
MAX_PROMPT_WORDS = 50
MAX_SESSION_TOKENS = 10_000
MAX_HISTORY = 6

SYSTEM_PROMPT = (
    "You are a helpful assistant. Your name is neon_bot. "
    "In the first response, introduce yourself. Give short and concise answers."
)


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


st.title("Neon Bot")

api_key = get_api_key()
if not api_key:
    st.error("GROQ_API_KEY not found. Add it in Streamlit Secrets.")
    st.stop()

client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.total_tokens = 0

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask something")

if prompt:
    if len(prompt.split()) > MAX_PROMPT_WORDS:
        st.warning("Your prompt is too long. Try a shorter one.")
        st.stop()

    if st.session_state.total_tokens > MAX_SESSION_TOKENS:
        st.warning("You exceeded the token limit for this session.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = st.session_state.messages[-MAX_HISTORY:]

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model=MODEL,
            temperature=0.7,
            stream=True,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *history],
        )

        def generate():
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        reply = st.write_stream(generate())

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.session_state.total_tokens += (len(prompt) + len(reply)) // 4
