from langchain_community.document_loaders import PyMuPDFLoader
import os


def load_pdf(uploaded_file):
    os.makedirs("uploads", exist_ok=True)
    file_path = os.path.join("uploads", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    loader = PyMuPDFLoader(file_path)
    documents = loader.load()
    return documents
