import os
import sys
from pathlib import Path
import logging
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

load_dotenv(dotenv_path=ROOT / ".env", override=False)
from agents.guardian_agent import GuardianAgent

st.set_page_config(page_title="Guardian Agent", page_icon="🛡️", layout="wide")

# Configure logging so GuardianAgent logs are visible in terminal
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("agents.guardian_agent").setLevel(logging.DEBUG)

if "agent" not in st.session_state:
    st.session_state.agent = GuardianAgent()
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("Guardian Agent")


for role, content in st.session_state.messages:
    with st.chat_message(role):
        st.markdown(content)

prompt = st.chat_input("Ask about tables used, data accessed, models, or AI-workflows")
if prompt:
    st.session_state.messages.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = st.session_state.agent.answer(prompt)
                if isinstance(result, dict) and result.get("graph_html"):
                    components.html(result["graph_html"], height=650, scrolling=True)
                    answer = result.get("result", "")
                else:
                    answer = result.get("result", "") if isinstance(result, dict) else str(result)
            except Exception as e:
                answer = f"Error: {e}"
        st.markdown(answer)
    st.session_state.messages.append(("assistant", answer))
