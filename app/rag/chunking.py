"""
app/rag/chunking.py

Découpe les Document LangChain en chunks de taille raisonnable,
adaptés à la recherche sémantique et à la fenêtre de contexte du LLM.
"""

import logging

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings

logger = logging.getLogger(__name__)


def split_documents(documents: list[Document]) -> list[Document]:
    """
    Découpe une liste de Document en chunks plus petits.

    On utilise RecursiveCharacterTextSplitter : il essaie de couper aux
    frontières naturelles (paragraphes, phrases) avant de couper brutalement,
    ce qui préserve mieux le sens de chaque chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    # On ajoute un index de chunk dans les métadonnées : utile pour
    # débugger et pour éviter les doublons lors de ré-indexations futures.
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    logger.info(
        "Découpage : %d documents -> %d chunks (taille=%d, overlap=%d)",
        len(documents), len(chunks), settings.chunk_size, settings.chunk_overlap,
    )
    return chunks


if __name__ == "__main__":
    # Test rapide : python -m app.rag.chunking
    logging.basicConfig(level=logging.INFO)
    from app.services.document_loader import load_all_documents

    docs = load_all_documents(settings.documents_path)
    chunks = split_documents(docs)

    print(f"\n{len(chunks)} chunks générés.\n")
    for c in chunks[:3]:
        print("---")
        print("Source :", c.metadata.get("source"), "| chunk", c.metadata.get("chunk_index"))
        print("Longueur :", len(c.page_content), "caractères")
        print("Contenu :", c.page_content[:150].replace("\n", " "), "...")