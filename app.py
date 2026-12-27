import os
import json
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

import chat_db

# Load the Ollama integration only when it is needed.
try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None


# -----------------------------------------------------------------------------
# 1. Page and environment setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Open-Source AI Chatbot",
    page_icon=":material/smart_toy:",
    layout="wide",
)

load_dotenv()

# Configure LangSmith tracing from .env. Modern names are preferred, while the
# legacy LangChain names are included for compatibility with existing projects.
langsmith_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
langsmith_endpoint = os.getenv("LANGSMITH_ENDPOINT") or os.getenv("LANGCHAIN_ENDPOINT")

if langsmith_key:
    os.environ["LANGSMITH_API_KEY"] = langsmith_key
    os.environ["LANGCHAIN_API_KEY"] = langsmith_key

    tracing_enabled = os.getenv("LANGSMITH_TRACING", os.getenv("LANGCHAIN_TRACING_V2", "true")).lower()
    os.environ["LANGSMITH_TRACING"] = "true" if tracing_enabled in {"1", "true", "yes", "on"} else "false"
    os.environ["LANGCHAIN_TRACING_V2"] = os.environ["LANGSMITH_TRACING"]

    if langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = langsmith_endpoint
        os.environ["LANGCHAIN_ENDPOINT"] = langsmith_endpoint

    os.environ["LANGSMITH_PROJECT"] = os.getenv(
        "LANGSMITH_PROJECT",
        os.getenv("LANGCHAIN_PROJECT_NAME", "Open-Source Chatbot"),
    )


# -----------------------------------------------------------------------------
# 2. Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { border-right: 1px solid rgba(128, 128, 128, 0.15); }
    [data-testid="stChatMessage"] { border-radius: 14px; padding: 0.75rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 3. Session-state initialization
# -----------------------------------------------------------------------------
chat_db.init_db()

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.conversation_id = None


def add_user_message(content):
    """Show and store a question, starting a new conversation if needed."""
    if st.session_state.conversation_id is None:
        title = " ".join(content.split())[:40]
        st.session_state.conversation_id = chat_db.create_conversation(title)
    chat_db.save_message(st.session_state.conversation_id, "user", content)
    st.session_state.messages.append({"role": "user", "content": content})


def open_conversation(conversation_id):
    """Load a saved conversation, or start an empty one when the id is None."""
    st.session_state.conversation_id = conversation_id
    st.session_state.messages = [] if conversation_id is None else chat_db.load_messages(conversation_id)


def delete_current_conversation():
    chat_db.delete_conversation(st.session_state.conversation_id)
    open_conversation(None)


# The input stays at the bottom of the page. Reading it here saves the question
# before the sidebar lists the conversations.
question = st.chat_input("Ask a question...", accept_file=False)
if question:
    add_user_message(question)


# -----------------------------------------------------------------------------
# 4. Model and provider configuration
# -----------------------------------------------------------------------------
groq_key = os.getenv("GROQ_API_KEY")

# Open-weight models only. Groq hosts them on a free, rate-limited plan:
# https://console.groq.com/docs/models
GROQ_MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
# These run on your own machine and fit in about 16 GB of RAM:
# https://ollama.com/library
OLLAMA_MODELS = ["gemma4:e4b", "nemotron-3.5-bolt:e4b", "granite4.2:8b", "gemma4:e2b", "lfm3:1.7b"]
tracing_status = "Connected" if langsmith_key else "Not configured"

with st.sidebar:
    st.markdown("### :material/settings: Chat controls")

    provider = st.segmented_control(
        "Provider",
        options=["Groq", "Ollama"],
        default="Groq",
        required=True,
    )

    if provider == "Groq":
        model = st.selectbox("Groq model", GROQ_MODELS)
    else:
        model = st.selectbox(
            "Ollama model",
            OLLAMA_MODELS,
            accept_new_options=True,
            help="Choose a model or type the name of any other one.",
        )
        st.caption("Download it once before chatting:")
        st.code(f"ollama pull {model}", language="bash")

    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)
    max_tokens = st.slider("Maximum response tokens", 100, 4000, 1000, 100)

    system_prompt = st.text_area(
        "Assistant behavior",
        value="You are a helpful, accurate, and concise assistant. If you are unsure, say so.",
        height=110,
    )

    st.markdown("#### Status")
    if provider == "Groq":
        st.caption("Groq key" + (" :green-badge[Ready]" if groq_key else " :red-badge[Missing]"))
    else:
        st.caption("Ollama :gray-badge[Local]")

    st.caption(f"LangSmith :blue-badge[{tracing_status}]")

    st.markdown("#### Conversations")
    st.button(":material/add: New chat", width="stretch", on_click=open_conversation, args=(None,))
    st.button(
        ":material/delete: Delete chat",
        width="stretch",
        disabled=st.session_state.conversation_id is None,
        on_click=delete_current_conversation,
    )

    for conversation in chat_db.list_conversations():
        st.button(
            conversation["title"],
            key=f"conversation_{conversation['id']}",
            width="stretch",
            type="primary" if conversation["id"] == st.session_state.conversation_id else "tertiary",
            on_click=open_conversation,
            args=(conversation["id"],),
        )


# -----------------------------------------------------------------------------
# 5. Prompt and model helpers
# -----------------------------------------------------------------------------
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "{system_prompt}"),
        ("placeholder", "{history}"),
        ("human", "{question}"),
    ]
)


def build_history():
    """Convert Streamlit chat history into LangChain message objects."""
    history = []
    # The last message is the current question, which the prompt adds itself.
    for message in st.session_state.messages[:-1]:
        if message["role"] == "user":
            history.append(HumanMessage(content=message["content"]))
        elif message["role"] == "assistant":
            history.append(AIMessage(content=message["content"]))
    return history


def create_model():
    """Create the selected provider/model with the current generation settings."""
    if provider == "Groq":
        if not groq_key:
            raise ValueError("GROQ_API_KEY was not found in your .env file.")

        # Keep reasoning short so it does not use up the response token limit.
        return ChatGroq(
            api_key=groq_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort="none" if model.startswith("qwen/") else "low",
        )

    if ChatOllama is None:
        raise ValueError("langchain-ollama is missing. Add it to requirements.txt and install the requirements.")

    return ChatOllama(
        model=model,
        temperature=temperature,
        num_predict=max_tokens,
        reasoning=False,
    )


def stream_response(question):
    """Stream provider tokens so the UI updates while the model generates."""
    model_instance = create_model()
    chain = prompt_template | model_instance

    for chunk in chain.stream(
        {
            "system_prompt": system_prompt,
            "history": build_history(),
            "question": question,
        }
    ):
        if chunk.content:
            yield chunk.content


# -----------------------------------------------------------------------------
# 6. Main chat interface
# -----------------------------------------------------------------------------
st.title("AI Q&A Assistant", text_alignment="left")
st.caption("Chat with free open-source models, hosted on Groq or running locally with Ollama.")

# Display the complete conversation from session state.
for message in st.session_state.messages:
    avatar = ":material/person:" if message["role"] == "user" else ":material/smart_toy:"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# Show starter prompts before the first message.
if not st.session_state.messages:
    st.markdown("#### Try a prompt")
    suggestions = {
        "Explain a concept": "Explain LangChain in simple terms",
        "Write code": "Write a Python function to reverse a string",
        "Plan a project": "Help me plan a Streamlit chatbot project",
    }

    selected = st.pills(
        "Choose a starter prompt",
        options=list(suggestions.keys()),
        label_visibility="collapsed",
    )

    if selected:
        prompt = suggestions[selected]
        add_user_message(prompt)
        st.rerun()

# Answer the latest unanswered message, whether typed or picked from a starter.
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        try:
            response = st.write_stream(stream_response(st.session_state.messages[-1]["content"]))
            chat_db.save_message(st.session_state.conversation_id, "assistant", response)
        except Exception as error:
            response = f"Unable to generate a response: {error}"
            st.error(response)

    st.session_state.messages.append({"role": "assistant", "content": response})


# -----------------------------------------------------------------------------
# 7. Download and usage tools
# -----------------------------------------------------------------------------
if st.session_state.messages:
    transcript = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "provider": provider,
        "model": model,
        "messages": st.session_state.messages,
    }

    st.download_button(
        "Download transcript",
        data=json.dumps(transcript, indent=2, ensure_ascii=False),
        file_name="chat-transcript.json",
        mime="application/json",
        icon=":material/download:",
        width="stretch",
    )
