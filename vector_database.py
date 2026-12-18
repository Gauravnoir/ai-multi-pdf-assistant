
import os
import uuid

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "pdf_assistant"


def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def create_vector_database(documents):

    os.makedirs(PERSIST_DIR, exist_ok=True)

    # Create a new database folder for each upload batch
    database_id = str(uuid.uuid4())
    database_path = os.path.join(PERSIST_DIR, database_id)

    embeddings = get_embeddings()

    vectorstore = Chroma(
        persist_directory=database_path,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    if documents:
        vectorstore.add_documents(documents)

    return vectorstore


def load_vector_database():

    raise NotImplementedError(
        "Load the specific database folder created for the upload batch."
    )


def search_documents(vectorstore, question, k=5):

    return vectorstore.similarity_search(
        question,
        k=k
    )
