import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_fireworks import FireworksEmbeddings

def process_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(docs)

    embeddings = FireworksEmbeddings(
        model="nomic-ai/nomic-embed-text-v1",
        fireworks_api_key=os.getenv("FIREWORKS_API_KEY")
    )

    vector_store = FAISS.from_documents(chunks, embeddings)

    return vector_store