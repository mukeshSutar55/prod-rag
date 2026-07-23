import os
import sys
import tempfile
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

import streamlit as st


PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")
st.title("RAG Chatbot")
st.caption("Upload a document, then ask questions about it.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("Settings")
    index_name = st.text_input("Pinecone index name", value="prod-rag-index")
    top_k = st.slider("Top relevant chunks", min_value=1, max_value=10, value=5)
    

# ---------- Upload & index ----------

uploaded_files = st.file_uploader(
    "Upload documents",
    type=["pdf", "docx", "txt", "md", "html"],
    accept_multiple_files=True,
)

if uploaded_files:
    file_names = ", ".join(uploaded_file.name for uploaded_file in uploaded_files)
    st.info(f"Selected files: {file_names}")

if st.button("Submit Documents", type="primary", disabled=not uploaded_files):
    from app.chat.pipeline import ingest_and_index_document

    indexed_names = []
    for uploaded_file in uploaded_files:
        file_bytes = uploaded_file.read()
        if not file_bytes:
            st.error(f"Uploaded file '{uploaded_file.name}' appears to be empty or could not be read.")
            continue

        with tempfile.NamedTemporaryFile(
            mode="wb",
            delete=False,
            suffix=os.path.splitext(uploaded_file.name)[1] or ".txt",
        ) as tmp:
            tmp.write(file_bytes)
            temp_path = tmp.name

        try:
            with st.spinner(
                f"Parsing and indexing '{uploaded_file.name}'. This can take a moment since embeddings are generated remotely..."
            ):
                ingest_and_index_document(
                    file_path=temp_path,
                    source_name=uploaded_file.name,
                    index_name=index_name,
                )
            indexed_names.append(uploaded_file.name)
        except Exception as e:
            st.error(f"Failed to index '{uploaded_file.name}': {e}")
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    if indexed_names:
        st.session_state.chat_history = []
        st.success(f"Indexed files: {', '.join(indexed_names)}")

st.divider()
st.subheader("Chat with your document")

# ---------- Chat history ----------

for turn in st.session_state.chat_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["text"])

# ---------- New question ----------

user_question = st.chat_input("Ask something about your document...")

if user_question:
    from app.chat.pipeline import answer_query

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context and generating an answer..."):
            try:
                result = answer_query(
                    index_name=index_name,
                    query=user_question,
                    top_k=top_k,
                    chat_history=st.session_state.chat_history,
                )
                answer = result.get("answer", "")
            except Exception as e:
                answer = f"Something went wrong: {e}"

        st.markdown(answer)

    st.session_state.chat_history.append({"role": "user", "text": user_question})
    st.session_state.chat_history.append({"role": "assistant", "text": answer})