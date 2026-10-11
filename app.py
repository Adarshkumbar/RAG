from pathlib import Path

from src.simplerag.data_loader import load_all_documents
# from src.simplerag.embedding import EmbeddingPipeline
from src.simplerag.vectorstore import FaissVectorStore
from src.simplerag.search import RAGSearch


if __name__ == "__main__":
    pdf_dir = Path("data") / "pdfs"

    # docs = load_all_documents(str(pdf_dir))

    # print(docs)

    ## Call below for the embedding pipeline
    # chunks = EmbeddingPipeline().chunk_documents(docs)
    # chunkVectors = EmbeddingPipeline().embed_documents(chunks)
    # print(chunkVectors)

    ## Vector store creating and saving things
    # store = FaissVectorStore(persist_dir="data/faiss_index", embedding_model_name="all-MiniLM-L6-v2", index_path=None)
    # store.build_from_documents(docs)


    ## If u have already created the vector store, you can load it and perform search
    store = FaissVectorStore(persist_dir="data/faiss_index", embedding_model_name="all-MiniLM-L6-v2", index_path=None)
    store.load()
    # print(store.query("Java interview questions", top_k=3))

    rag_search = RAGSearch(persist_dir="data/faiss_index", embedding_model_name="all-MiniLM-L6-v2", index_path=None)
    query = "What is the difference between Java and Python?"
    response = rag_search.search_and_summarize(query, top_k=3)
    print(f"Query: {query}\nResponse: {response}")
    
