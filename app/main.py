import os
import sys
import tempfile
import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from streamlit_cookies_controller import CookieController

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import auth
from app import chat_store

logging.getLogger("streamlit.watcher.local_sources_watcher").setLevel(logging.ERROR)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.FileHandler("app.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")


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

        /* Conversation list buttons in the sidebar */
        .conv-active button {
            font-weight: 600 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_INDEX_NAME = "prod-rag-index"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "active_index_name" not in st.session_state:
    st.session_state.active_index_name = None

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None


def _load_user_conversations(user_id: str) -> None:
    """Populate session state from the user's most recent conversation,
    creating one if they don't have any yet. Called right after we learn
    who the user is (cookie restore or fresh sign-in)."""
    conversations = chat_store.list_conversations(user_id)
    if conversations:
        latest = conversations[0]
        st.session_state.conversation_id = latest["id"]
        st.session_state.active_index_name = latest["index_name"]
        st.session_state.chat_history = chat_store.fetch_history(user_id, latest["id"])
    else:
        new_id = chat_store.create_conversation(user_id, DEFAULT_INDEX_NAME)
        st.session_state.conversation_id = new_id
        st.session_state.active_index_name = DEFAULT_INDEX_NAME
        st.session_state.chat_history = []


cookies = CookieController()

if "user_id" not in st.session_state:
    access_token = cookies.get("sb_access_token")
    refresh_token = cookies.get("sb_refresh_token")
    if access_token and refresh_token:
        session = auth.restore_session(access_token, refresh_token)
        if session and session.user:
            st.session_state.user_id = session.user.id
            st.session_state.user_email = session.user.email
            _load_user_conversations(session.user.id)

if "user_id" not in st.session_state:
    st.markdown('<div class="app-title">🤖 RAG Chatbot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Log in to access your documents and chat history.</div>',
        unsafe_allow_html=True,
    )

    login_tab, signup_tab = st.tabs(["Log in", "Sign up"])

    with login_tab:
        with st.form("login_form"):
            login_email = st.text_input("Email", key="login_email")
            login_password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Log in", type="primary", use_container_width=True)

        if submitted:
            if not login_email or not login_password:
                st.error("Enter both email and password.")
            else:
                ok, session, message = auth.sign_in(login_email, login_password)
                if ok and session:
                    cookies.set("sb_access_token", session.access_token)
                    cookies.set("sb_refresh_token", session.refresh_token)
                    st.session_state.user_id = session.user.id
                    st.session_state.user_email = session.user.email
                    _load_user_conversations(session.user.id)
                    st.rerun()
                else:
                    st.error(message)

    with signup_tab:
        with st.form("signup_form"):
            signup_email = st.text_input("Email", key="signup_email")
            signup_password = st.text_input(
                "Password", type="password", key="signup_password",
                help="At least 6 characters.",
            )
            signup_submitted = st.form_submit_button("Create account", use_container_width=True)

        if signup_submitted:
            if not signup_email or not signup_password:
                st.error("Enter both email and password.")
            else:
                ok, message = auth.sign_up(signup_email, signup_password)
                if ok:
                    st.success(message)
                else:
                    st.error(message)

    st.stop()

# ---------------------------------------------------------------------------
# Sidebar — account, conversation switcher, and settings for the active chat.
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Account")
    st.caption(st.session_state.get("user_email", "Logged in"))
    if st.button("Log out", use_container_width=True):
        auth.sign_out()
        cookies.remove("sb_access_token")
        cookies.remove("sb_refresh_token")
        for key in ("user_id", "user_email", "chat_history", "active_index_name", "conversation_id"):
            st.session_state.pop(key, None)
        st.rerun()

    st.divider()
    st.markdown("### Chats")

    # "New chat" now only ever CREATES a conversation. It never deletes
    # anything — earlier conversations stay listed below and are still
    # fully accessible.
    if st.button("＋ New chat", type="primary", use_container_width=True):
        new_id = chat_store.create_conversation(
            st.session_state.user_id,
            st.session_state.active_index_name or DEFAULT_INDEX_NAME,
        )
        if new_id:
            st.session_state.conversation_id = new_id
            st.session_state.chat_history = []
            st.rerun()
        else:
            st.error("Couldn't start a new chat. Check the logs for details.")

    conversations = chat_store.list_conversations(st.session_state.user_id)
    for conv in conversations:
        label = conv.get("title") or "Untitled chat"
        is_active = conv["id"] == st.session_state.conversation_id
        button_label = f"● {label}" if is_active else f"○ {label}"
        if st.button(button_label, key=f"conv_{conv['id']}", use_container_width=True):
            st.session_state.conversation_id = conv["id"]
            st.session_state.active_index_name = conv["index_name"]
            st.session_state.chat_history = chat_store.fetch_history(
                st.session_state.user_id, conv["id"]
            )
            st.rerun()

    st.divider()
    st.markdown("### Settings")

    index_name = st.text_input(
        "Pinecone index",
        value=st.session_state.active_index_name or DEFAULT_INDEX_NAME,
        help="The index this conversation's questions are answered from. "
        "Changing it only affects the currently active chat.",
    )
    # Keep the conversation's stored index_name in sync if the user edits it.
    st.session_state.active_index_name = index_name

    top_k = st.slider("Chunks retrieved", min_value=1, max_value=10, value=5)

# Header
st.markdown('<div class="app-title">🤖 RAG Chatbot</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Upload a document, then ask questions about it.</div>',
    unsafe_allow_html=True,
)

upload_label = "📄 Add documents" if st.session_state.chat_history else "📄 Upload documents to get started"

with st.expander(upload_label, expanded=not st.session_state.chat_history):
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
                    namespace=st.session_state.user_id,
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
            # Adding documents to the index this conversation already uses
            # should never wipe the visible chat history. It just adds
            # more material for the same conversation to draw on.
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
# script rerun, so as long as chat_history isn't being cleared unexpectedly,
# all prior messages stay visible.
for turn in st.session_state.chat_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["text"])

user_question = st.chat_input("Ask something about your document...")

if user_question:
    from app.chat.pipeline import answer_query

    # Every conversation is created with a conversation_id up front (either
    # at login/signup or via "New chat"), so this should always be set —
    # but guard against it just in case session state was restored oddly.
    if st.session_state.conversation_id is None:
        new_id = chat_store.create_conversation(st.session_state.user_id, index_name)
        st.session_state.conversation_id = new_id
        st.session_state.active_index_name = index_name

    query_index_name = st.session_state.active_index_name

    # Append the user's turn to history immediately, then rerun so the
    # render loop above (single source of truth for what's on screen)
    # picks it up along with everything before it.
    st.session_state.chat_history.append({"role": "user", "text": user_question})
    save_error = chat_store.save_message(
        st.session_state.user_id,
        st.session_state.conversation_id,
        "user",
        user_question,
    )
    if save_error:
        st.warning(f"⚠️ Couldn't save to history: {save_error}")

    # Auto-title a fresh conversation from its first message, so the
    # sidebar list doesn't show a wall of "New chat" entries.
    if len(st.session_state.chat_history) == 1:
        auto_title = user_question.strip()[:60]
        chat_store.rename_conversation(
            st.session_state.user_id, st.session_state.conversation_id, auto_title
        )

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = answer_query(
                    index_name=query_index_name,
                    query=user_question,
                    user_id=st.session_state.user_id,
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
    save_error = chat_store.save_message(
        st.session_state.user_id,
        st.session_state.conversation_id,
        "assistant",
        answer,
    )
    if save_error:
        st.warning(f"⚠️ Couldn't save to history: {save_error}")