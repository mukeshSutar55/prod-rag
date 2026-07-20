from typing import List

from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document


class WebDocumentLoader:
    """Loader for one or more web pages into LangChain Documents."""

    def __init__(self, urls: List[str]):
        if not urls:
            raise ValueError("At least one URL is required.")
        self.urls = urls

    def load_documents(self) -> List[Document]:
        """Load documents from one or more URLs."""
        documents: List[Document] = []

        for url in self.urls:
            loader = WebBaseLoader(url)
            docs = loader.load()
            if not docs or not any(d.page_content.strip() for d in docs):
                raise ValueError(f"No extractable text found in web document: {url}")
            documents.extend(docs)

        return documents
