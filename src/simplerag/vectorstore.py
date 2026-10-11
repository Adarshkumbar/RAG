import os
import pickle
import faiss
import numpy as np
from typing import List, Any
from sentence_transformers import SentenceTransformer
from src.simplerag.embedding import EmbeddingPipeline

# USING FAISS HERE

class FaissVectorStore:
    def __init__(self, persist_dir: str, embedding_model_name: str = "all-MiniLM-L6-v2", index_path: str = None, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index = None
        self.meta_data = []
        self.embedding_model_name = embedding_model_name
        self.model = SentenceTransformer(embedding_model_name)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        print(f"[Info] Initialized FaissVectorStore with model: {embedding_model_name}, index_path: {index_path}, chunk_size: {chunk_size}, chunk_overlap: {chunk_overlap}")

    def build_from_documents(self, documents: List[Any]):
        """
        Build a FAISS index from the given documents.
        Args:
            documents (List[Any]): List of documents to be indexed.
        """
        embedding_pipeline = EmbeddingPipeline(
            model_name=self.embedding_model_name,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            model=self.model,
        )
        chunks = embedding_pipeline.chunk_documents(documents)
        embeddings = embedding_pipeline.embed_documents(chunks)

        metaDatas = [{"text": chunk.page_content, "metadata": chunk.metadata} for chunk in chunks]
        self.add_embeddings(embeddings, metaDatas)
        self.save()
        print(f"[Info] Vector Store built and saved to {self.persist_dir}")

    def add_embeddings(self, embeddings: np.ndarray, metaDatas: List[dict]):
        """
        Add embeddings and their corresponding metadata to the FAISS index.
        Args:
            embeddings (np.ndarray): Array of embeddings to be added.
            metaDatas (List[dict]): List of metadata corresponding to the embeddings.
        """
        if self.index is None:
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dimension)
            print(f"[Info] Created new FAISS index with dimension: {dimension}")

        self.index.add(embeddings)

        if metaDatas:
            self.meta_data.extend(metaDatas)
        print(f"[Info] Added {len(embeddings)} embeddings to the FAISS index.")


    def save(self):
        """
        Save the FAISS index and metadata to disk.
        """
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "meta_data.pkl")

        faiss.write_index(self.index, faiss_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.meta_data, f)
        print(f"[Info] FAISS index saved to {faiss_path} and metadata saved to {meta_path}")


    def load(self):
        """
        Load the FAISS index and metadata from disk.
        """
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "meta_data.pkl")
        self.index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            self.meta_data = pickle.load(f)
        print(f"[Info] FAISS index loaded from {faiss_path} and metadata loaded from {meta_path}")

    def search(self, query: np.ndarray, top_k: int = 5) -> List[dict]:
        """
        Search the FAISS index for the most similar documents to the given query.
        Args:
            query (np.ndarray): The query embedding to search for.
            top_k (int): The number of top results to return.
        Returns:
            List[dict]: List of metadata for the top_k most similar documents.
        """
        D, I = self.index.search(query, top_k)
        results = []
        for idx, distance in zip(I[0], D[0]):
            if idx < len(self.meta_data):
                meta = self.meta_data[idx] if idx < len(self.meta_data) else None
                results.append({"metadata": meta, "distance": distance})
        return results

    def query(self, query_text: str, top_k: int = 5) -> List[dict]:
        """
        Generate an embedding for the query text and search the FAISS index.
        Args:
            query_text (str): The query text to be embedded and searched.
            top_k (int): The number of top results to return.
        Returns:
            List[dict]: List of metadata for the top_k most similar documents.
        """
        print(f"[Info] Querying FAISS index with text: {query_text}")
        query_embedding = self.model.encode([query_text]).astype("float32")
        return self.search(query_embedding, top_k=top_k)