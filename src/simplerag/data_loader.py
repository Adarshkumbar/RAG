### Reading the actual file's data

from pathlib import Path
from typing import Any, List
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader
from langchain_community.document_loaders import JSONLoader

def load_all_documents(data_dir: str) -> List[Any]:
    """
    Load documents from a given file path based on the file extension.
    Supprted: PDF, TXT, CSV, Excel, DOCX, JSON
    Args:
        file_path (str): The path to the file to be loaded.
    """

    ### Use project root data folder
    data_folder = Path(data_dir).resolve()
    print(f"[Dubug] Loading documents from: {data_folder}")
    documents = []

    # PDF files
    pdf_files = list(data_folder.glob("**/*.pdf"))
    print(f"[Debug] Found {len(pdf_files)} PDF files.")
    for pdf_file in pdf_files:
        print(f"[Debug] Loading PDF file: {pdf_file}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            loaded = loader.load()
            print(f"[Debug] Loaded {len(documents)} documents from {pdf_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[Error] Failed to load {pdf_file}: {e}")

    return documents
    # TXT files
    # CSV files
    # Excel files
    # DOCX files