"""
app/services/document_loader.py

Loader unifié capable de charger des documents PDF, DOCX, JSON (export Jira)
et Markdown depuis le dossier data/documents, et de les convertir en objets
langchain_core.documents.Document standardisés avec métadonnées.

Chaque document se voit également attribuer une date d'événement
("document_date", entier AAAAMMJJ) lue depuis data/documents/document_dates.json,
utilisée par la fonctionnalité de rattrapage par période.
"""

import json
import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".json": "jira_export",
    ".md": "confluence",
}

DEFAULT_ACCESS_ROLE = "general"
DOCUMENT_DATES_FILENAME = "document_dates.json"
UNKNOWN_DATE = 0


def date_str_to_int(date_str: str) -> int:
    if not date_str:
        return UNKNOWN_DATE
    try:
        return int(date_str.replace("-", ""))
    except ValueError:
        return UNKNOWN_DATE


def load_document_dates(documents_dir: Path) -> dict:
    dates_path = documents_dir / DOCUMENT_DATES_FILENAME
    if not dates_path.exists():
        return {}
    try:
        with open(dates_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        logger.exception("Impossible de lire %s.", dates_path)
        return {}


def load_pdf(file_path: Path) -> list[Document]:
    loader = PyPDFLoader(str(file_path))
    docs = loader.load()
    for doc in docs:
        doc.metadata.update({
            "source": file_path.name,
            "doc_type": "pdf",
        })
    return docs


def load_docx(file_path: Path) -> list[Document]:
    loader = Docx2txtLoader(str(file_path))
    docs = loader.load()
    for doc in docs:
        doc.metadata.update({
            "source": file_path.name,
            "doc_type": "docx",
        })
    return docs


def load_markdown(file_path: Path) -> list[Document]:
    text = file_path.read_text(encoding="utf-8")
    return [
        Document(
            page_content=text,
            metadata={
                "source": file_path.name,
                "doc_type": "confluence",
            },
        )
    ]


def load_jira_json(file_path: Path) -> list[Document]:
    with open(file_path, "r", encoding="utf-8") as f:
        tickets = json.load(f)

    documents = []
    for ticket in tickets:
        content = (
            f"Ticket {ticket.get('id')} : {ticket.get('title')}\n"
            f"Statut : {ticket.get('status')}\n"
            f"Priorité : {ticket.get('priority')}\n"
            f"Assigné à : {ticket.get('assignee')}\n"
            f"Description : {ticket.get('description')}\n"
            f"Créé le : {ticket.get('created')}\n"
            f"Résolu le : {ticket.get('resolved') or 'Non résolu'}"
        )
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": file_path.name,
                    "doc_type": "jira_export",
                    "ticket_id": ticket.get("id"),
                    "status": ticket.get("status"),
                    "document_date": date_str_to_int(ticket.get("created", "")),
                },
            )
        )
    return documents


_LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".json": load_jira_json,
    ".md": load_markdown,
}


def load_document(file_path: Path) -> list[Document]:
    suffix = file_path.suffix.lower()
    loader_fn = _LOADERS.get(suffix)
    if loader_fn is None:
        logger.warning("Format non supporté, fichier ignoré : %s", file_path.name)
        return []

    try:
        docs = loader_fn(file_path)
        logger.info("Chargé : %s (%d document(s))", file_path.name, len(docs))
        return docs
    except Exception as exc:
        logger.error("Erreur lors du chargement de %s : %s", file_path.name, exc)
        return []


def load_all_documents(documents_dir) -> list[Document]:
    documents_dir = Path(documents_dir)
    all_docs: list[Document] = []

    if not documents_dir.exists():
        raise FileNotFoundError(f"Dossier introuvable : {documents_dir}")

    document_dates = load_document_dates(documents_dir)

    files = sorted(documents_dir.iterdir())
    for file_path in files:
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs = load_document(file_path)
            date = date_str_to_int(document_dates.get(file_path.name, ""))
            for d in docs:
                d.metadata.setdefault("document_date", date)
            all_docs.extend(docs)

    logger.info("Total : %d documents chargés depuis %s", len(all_docs), documents_dir)
    return all_docs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    docs = load_all_documents("data/documents")
    print(f"\n{len(docs)} documents chargés au total.\n")
    for d in docs[:3]:
        print("---")
        print("Source :", d.metadata.get("source"))
        print("Type :", d.metadata.get("doc_type"))
        print("Extrait :", d.page_content[:150].replace("\n", " "), "...")
