"""
app/rag/vectorstore.py

Gère la base vectorielle ChromaDB : création des embeddings,
persistance sur disque, et rechargement pour la recherche.
"""

import logging

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from app.core.config import settings

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "technova_knowledge_base"

# L'embedding function est réutilisée à la fois pour indexer et pour chercher.
# Il faut IMPÉRATIVEMENT utiliser le même modèle d'embedding aux deux étapes,
# sinon les vecteurs ne sont pas comparables.
def get_embedding_function() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)


def build_vectorstore(chunks: list[Document]) -> Chroma:
    """
    Construit (ou reconstruit) la base vectorielle à partir de chunks,
    et la persiste sur disque dans settings.vectordb_path.
    """
    embeddings = get_embedding_function()

    logger.info("Génération des embeddings et indexation de %d chunks...", len(chunks))
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=_COLLECTION_NAME,
        persist_directory=settings.vectordb_path,
    )
    logger.info("Index ChromaDB créé et persisté dans : %s", settings.vectordb_path)
    return vectorstore


def add_documents_to_vectorstore(vectorstore: Chroma, chunks: list[Document]) -> int:
    """
    Ajoute de nouveaux chunks à un vector store déjà existant, sans tout
    reconstruire (utilisé par l'upload de documents depuis l'interface).
    Retourne le nombre de chunks ajoutés.
    """
    if not chunks:
        return 0
    vectorstore.add_documents(chunks)
    logger.info("Ajout de %d nouveaux chunks au vector store existant.", len(chunks))
    return len(chunks)


def document_already_indexed(vectorstore: Chroma, source_filename: str) -> bool:
    """
    Vérifie si un fichier portant ce nom est déjà présent dans l'index,
    pour éviter les doublons lors d'un nouvel upload.
    """
    existing = vectorstore.get(where={"source": source_filename})
    return bool(existing and existing.get("ids"))


def load_vectorstore() -> Chroma:
    """
    Recharge une base vectorielle déjà existante sur disque
    (utilisé par l'API, pour ne pas ré-indexer à chaque requête).
    """
    embeddings = get_embedding_function()
    vectorstore = Chroma(
        collection_name=_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=settings.vectordb_path,
    )
    return vectorstore


if __name__ == "__main__":
    # Construit l'index complet à partir de data/documents :
    # python -m app.rag.vectorstore
    logging.basicConfig(level=logging.INFO)
    from app.services.document_loader import load_all_documents
    from app.rag.chunking import split_documents

    docs = load_all_documents(settings.documents_path)
    chunks = split_documents(docs)
    vectorstore = build_vectorstore(chunks)

    # Petit test de recherche pour vérifier que ça fonctionne
    query = "Quelle est la politique de télétravail ?"
    results = vectorstore.similarity_search(query, k=3)

    print(f"\nRecherche : '{query}'\n")
    for r in results:
        print("---")
        print("Source :", r.metadata.get("source"))
        print("Contenu :", r.page_content[:200].replace("\n", " "), "...")