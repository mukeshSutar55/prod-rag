import os
import sys
import tempfile
import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

import streamlit as st

logging.getLogger("streamlit.watcher.local_sources_watcher").setLevel(logging.ERROR)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.FileHandler("app.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")

# ---------------------------------------------------------------------------
# Styling — quiet down default Streamlit chrome, tighten spacing, give chat
# bubbles a bit of shape so the conversation reads like a real chat.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        #MainMenu, footer, header {visibility: hidden;}
        .block-container {
            padding-top: 2rem;
            padding-bottom: 6rem;
            max-width: 880px;
        }

        /* Header */
        .app-title {
            font-size: 1.6rem;
            font-weight: 700;
            margin-bottom: 0.1rem;
        }
        .app-subtitle {
            color: rgba(120, 120, 130, 0.9);
            font-size: 0.95rem;
            margin-bottom: 1.4rem;
        }

        /* Chat bubbles */
        div[data-testid="stChatMessage"] {
            padding: 0.9rem 1.1rem;
            border-radius: 16px;
            margin-bottom: 0.6rem;
            box-shadow: none;
        }
        div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
            background: rgba(99, 102, 241, 0.08);
        }
        div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
            background: rgba(120, 120, 130, 0.06);
        }

        /* Sidebar tidy-up */
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
        }

        /* Uploader status pill */
        .status-pill {
            display: inline-block;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            background: rgba(34, 197, 94, 0.12);
            color: rgb(21, 128, 61);
            margin-bottom: 0.8rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "active_index_name" not in st.session_state:
    st.session_state.active_index_name = None

# ---------------------------------------------------------------------------
# Sidebar — settings only. Kept minimal: index name, top_k, and a reset
# action that only appears once it's actually relevant.
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Settings")

    index_locked = len(st.session_state.chat_history) > 0

    index_name = st.text_input(
        "Pinecone index",
        value=st.session_state.active_index_name or "prod-rag-index",
        disabled=index_locked,
        help="Locked once a conversation has started. Start a new chat to change it."
        if index_locked
        else "The index documents will be stored in / queried from.",
    )
    top_k = st.slider("Chunks retrieved", min_value=1, max_value=10, value=5)

    if index_locked:
        st.divider()
        st.caption(f"Active index: `{st.session_state.active_index_name}`")
        if st.button("↺ New chat", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.active_index_name = None
            st.rerun()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="app-title">🤖 RAG Chatbot</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Upload a document, then ask questions about it.</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Upload & index — collapsed into an expander so it doesn't compete with the
# chat once documents are already indexed.
# ---------------------------------------------------------------------------
upload_label = "📄 Add documents" if st.session_state.active_index_name else "📄 Upload documents to get started"

with st.expander(upload_label, expanded=st.session_state.active_index_name is None):
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "md", "html"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    submit_disabled = not uploaded_files
    if st.button("Index documents", type="primary", disabled=submit_disabled):
        from app.chat.pipeline import ingest_and_index_document

        indexed_names = []
        progress_area = st.empty()

        for i, uploaded_file in enumerate(uploaded_files, start=1):
            file_bytes = uploaded_file.read()
            if not file_bytes:
                st.error(f"'{uploaded_file.name}' appears to be empty or could not be read.")
                logger.warning("Empty upload rejected: %s", uploaded_file.name)
                continue

            with tempfile.NamedTemporaryFile(
                mode="wb",
                delete=False,
                suffix=os.path.splitext(uploaded_file.name)[1] or ".txt",
            ) as tmp:
                tmp.write(file_bytes)
                temp_path = tmp.name

            try:
                progress_area.info(
                    f"Indexing {i}/{len(uploaded_files)}: '{uploaded_file.name}'…"
                )
                ingest_and_index_document(
                    file_path=temp_path,
                    source_name=uploaded_file.name,
                    index_name=index_name,
                )
                indexed_names.append(uploaded_file.name)
                logger.info("Indexed '%s' into index=%s", uploaded_file.name, index_name)
            except Exception:
                logger.exception("Failed to index '%s' into index=%s", uploaded_file.name, index_name)
                st.error(f"Failed to index '{uploaded_file.name}'. Check the logs for details.")
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

        progress_area.empty()

        if indexed_names:
            # Only reset the conversation if we're switching to a DIFFERENT
            # index. Adding more documents to the index you're already
            # chatting with should NOT wipe the visible chat history.
            is_new_index = st.session_state.active_index_name != index_name
            if is_new_index:
                st.session_state.chat_history = []
            st.session_state.active_index_name = index_name
            st.success(f"Indexed: {', '.join(indexed_names)}")
            st.rerun()

if st.session_state.active_index_name:
    st.markdown(
        f'<span class="status-pill">● Ready — querying <code>{st.session_state.active_index_name}</code></span>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
if not st.session_state.chat_history:
    st.info("Ask a question below once your documents are indexed.")

# Render EVERY turn currently in history, in order. This runs on every
# script rerun, so as long as chat_history isn't being cleared unexpectedly
# (see the indexing fix above), all prior messages stay visible.
for turn in st.session_state.chat_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["text"])

user_question = st.chat_input("Ask something about your document...")

if user_question:
    from app.chat.pipeline import answer_query

    # Lock in the active index on the first message of a session, in case
    # the user never clicked "Index documents" this session (e.g. querying
    # an already-indexed collection from a prior run).
    if st.session_state.active_index_name is None:
        st.session_state.active_index_name = index_name
    query_index_name = st.session_state.active_index_name

    # Append the user's turn to history immediately, then rerun so the
    # render loop above (single source of truth for what's on screen)
    # picks it up along with everything before it.
    st.session_state.chat_history.append({"role": "user", "text": user_question})

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = answer_query(
                    index_name=query_index_name,
                    query=user_question,
                    top_k=top_k,
                    chat_history=st.session_state.chat_history,
                )
                answer = result.get("answer", "")
            except Exception:
                logger.exception(
                    "answer_query failed: index=%s query=%r", query_index_name, user_question
                )
                answer = "Sorry, something went wrong while generating an answer. Please try again."

        st.markdown(answer)

    st.session_state.chat_history.append({"role": "assistant", "text": answer})