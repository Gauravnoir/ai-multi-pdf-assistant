
import os

from langchain_community.document_loaders import (
    PyPDFLoader,
    PyMuPDFLoader,
    PDFPlumberLoader,
    UnstructuredPDFLoader,
)


def load_pdf(file_path):

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"PDF file not found: {file_path}"
        )

    loaders = [
        PyMuPDFLoader,
        PyPDFLoader,
        PDFPlumberLoader,
        UnstructuredPDFLoader,
    ]

    errors = []

    for loader_class in loaders:

        try:
            loader = loader_class(file_path)
            documents = loader.load()

            documents = [
                doc for doc in documents
                if doc.page_content.strip()
            ]

            if documents:
                print(
                    f"Successfully loaded using "
                    f"{loader_class.__name__}"
                )
                return documents

        except Exception as error:
            errors.append(
                f"{loader_class.__name__}: {error}"
            )

    raise ValueError(
        "Unable to extract readable text from PDF.\n"
        + "\n".join(errors)
    )
