from typing import Any, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from src.simplerag.data_loader import load_all_documents

class EmbeddingPipeline:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200, model=None):
        self.model = model if model is not None else SentenceTransformer(model_name)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        print(f"[Info] Initialized EmbeddingPipeline with model: {model_name}, chunk_size: {chunk_size}, chunk_overlap: {chunk_overlap}")

    def chunk_documents(self, documents: List[Any]) -> List[str]:
        """
        Split documents into smaller chunks for embedding.
        Args:
            documents (List[Any]): List of documents to be chunked.
        Returns:
            List[str]: List of document chunks.
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, 
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        print(f"[Info] Split documents into {len(chunks)} chunks.")
        return chunks

    def embed_documents(self, documents: List[Any]) -> np.ndarray:
        """
        Generate embeddings for the given documents.
        Args:
            documents (List[Any]): List of documents to be embedded.
        Returns:
            np.ndarray: Array of embeddings.

        """
        chunks = self.chunk_documents(documents)
        embeddings = self.model.encode([chunk.page_content for chunk in chunks], show_progress_bar=True, convert_to_numpy=True)
        print(f"[Info] Generated embeddings for {len(chunks)} chunks.")
        return embeddings

