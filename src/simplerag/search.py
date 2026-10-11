import os
from dotenv import load_dotenv
from src.simplerag.vectorstore import FaissVectorStore
from src.simplerag.data_loader import load_all_documents
from langchain_groq import ChatGroq

load_dotenv()

class RAGSearch:
    def __init__(self, persist_dir: str = "data/faiss_index", embedding_model_name: str = "all-MiniLM-L6-v2", index_path: str = None):
        self.vector_store = FaissVectorStore(persist_dir=persist_dir, embedding_model_name=embedding_model_name, index_path=index_path)

        #load or build the vector store

        faiss_index_path = os.path.join(persist_dir, "faiss.index")
        metadata_path = os.path.join(persist_dir, "meta_data.pkl")
        if not (os.path.exists(faiss_index_path) and os.path.exists(metadata_path)):
            documents = load_all_documents(os.path.join("data", "pdfs"))
            self.vector_store.build_from_documents(documents)
        else:
            self.vector_store.load()
        groq_api_key = os.getenv("GROQ_API_KEY")
        self.llm = ChatGroq(groq_api_key= groq_api_key, model_name="openai/gpt-oss-20b", temperature=0.1, max_tokens=1024)
        print(f"[Info] Initialized RAGSearch with persist_dir: {persist_dir}, embedding_model_name: {embedding_model_name}, index_path: {index_path}")

    def search_and_summarize(self, query: str, top_k: int = 3) -> str:
        """
        Perform a search on the vector store and summarize the results using the LLM.
        Args:
            query (str): The search query.
            top_k (int): The number of top results to retrieve.
        Returns:
            str: The summarized response from the LLM.
        """   
        results = self.vector_store.query(query, top_k=top_k)
        texts = [r["metadata"]["text"] for r in results if r["metadata"] is not None]
        context = "\n\n".join(texts)

        if not context:
            return "No relevant documents found."
        prompt = f"Given the following context:\n{context}\n\nAnswer the following question: {query}"
        response = self.llm.invoke([prompt])
        return response.content
        