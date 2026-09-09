"""
app/api/routes.py

Définit les routes exposées par l'API :
- POST /api/ask   : poser une question au chatbot RAG
- GET  /api/health : vérifier que l'API et le pipeline sont opérationnels
"""

import datetime
import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, UploadFile, File
from fastapi.responses import StreamingResponse

from app.models.schemas import (
    AskRequest, AskResponse, HealthResponse, SourceItem, UploadResponse,
    CatchupRequest, CatchupResponse, CatchupDocument, FeedbackRequest,
)
from app.core.config import settings
from app.services.document_loader import load_document, SUPPORTED_EXTENSIONS
from app.rag.chunking import split_documents
from app.rag.vectorstore import add_documents_to_vectorstore, document_already_indexed

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["rag"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    """Vérifie que l'API tourne et que le pipeline RAG est bien chargé."""
    pipeline = getattr(request.app.state, "pipeline", None)
    return HealthResponse(
        status="ok" if pipeline is not None else "pipeline non initialisé",
        ollama_model=settings.ollama_model,
        documents_indexed=pipeline is not None,
    )


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request):
    """
    Reçoit une question en langage naturel, interroge le pipeline RAG,
    et retourne la réponse générée accompagnée des sources utilisées.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Le pipeline RAG n'est pas encore prêt.")

    try:
        history = [turn.model_dump() for turn in payload.history]
        result = pipeline.answer(payload.question, history=history)
    except Exception as exc:
        logger.exception("Erreur lors du traitement de la question : %s", payload.question)
        raise HTTPException(status_code=500, detail=f"Erreur interne : {exc}") from exc

    return AskResponse(
        answer=result["answer"],
        sources=[SourceItem(**s) for s in result["sources"]],
    )


@router.post("/ask/stream")
def ask_stream(payload: AskRequest, request: Request):
    """
    Version en streaming de /ask : renvoie la réponse progressivement,
    token par token, au format NDJSON (une ligne JSON par événement).
    Permet à l'interface d'afficher le texte au fur et à mesure, comme
    ChatGPT, plutôt que d'attendre la réponse complète.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Le pipeline RAG n'est pas encore prêt.")

    history = [turn.model_dump() for turn in payload.history]

    def event_generator():
        try:
            for event in pipeline.answer_stream(payload.question, history=history):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as exc:
            logger.exception("Erreur pendant le streaming de la réponse.")
            yield json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@router.post("/upload", response_model=UploadResponse)
async def upload_document(request: Request, file: UploadFile = File(...)):
    """
    Reçoit un document (PDF, DOCX, JSON, MD), le sauvegarde dans data/documents,
    puis l'indexe immédiatement dans la base vectorielle en cours d'utilisation
    (pas besoin de redémarrer l'API pour pouvoir poser des questions dessus).
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Le pipeline RAG n'est pas encore prêt.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format non supporté : {suffix}. Formats acceptés : {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    if document_already_indexed(pipeline.vectorstore, file.filename):
        raise HTTPException(
            status_code=409,
            detail=f"'{file.filename}' est déjà indexé dans la base de connaissances.",
        )

    documents_dir = Path(settings.documents_path)
    documents_dir.mkdir(parents=True, exist_ok=True)
    destination = documents_dir / file.filename

    try:
        content = await file.read()
        destination.write_bytes(content)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la sauvegarde du fichier : {exc}") from exc

    docs = load_document(destination)
    if not docs:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail="Le fichier n'a pas pu être lu (corrompu ou vide). Il n'a pas été indexé.",
        )

    chunks = split_documents(docs)
    n_indexed = add_documents_to_vectorstore(pipeline.vectorstore, chunks)

    return UploadResponse(
        filename=file.filename,
        doc_type=SUPPORTED_EXTENSIONS[suffix],
        chunks_indexed=n_indexed,
        message=f"'{file.filename}' a été ajouté et indexé avec succès.",
    )


@router.post("/catchup", response_model=CatchupResponse)
def catchup(payload: CatchupRequest, request: Request):
    """
    Résume tout ce qui s'est passé (documents publiés) entre deux dates,
    pour un collaborateur revenant d'absence. Ne fait pas de recherche
    sémantique : récupère TOUS les documents publiés sur cette période,
    puis les fait résumer par le LLM.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Le pipeline RAG n'est pas encore prêt.")

    if payload.start_date > payload.end_date:
        raise HTTPException(status_code=400, detail="La date de début doit précéder la date de fin.")

    result = pipeline.catchup(payload.start_date, payload.end_date)
    return CatchupResponse(
        summary=result["summary"],
        documents_covered=[CatchupDocument(**d) for d in result["documents_covered"]],
    )


@router.post("/feedback")
def submit_feedback(payload: FeedbackRequest):
    """
    Enregistre un retour utilisateur (pouce levé/baissé) sur une réponse,
    dans un fichier JSONL (une ligne = un retour). Sert de base pour suivre
    la satisfaction au fil du temps et repérer les questions mal répondues.
    """
    feedback_path = Path(settings.documents_path).parent / "feedback.jsonl"
    feedback_path.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        "question": payload.question,
        "answer": payload.answer,
        "rating": payload.rating,
        "timestamp": datetime.datetime.utcnow().isoformat(),
    }
    try:
        with open(feedback_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Impossible d'enregistrer le retour : {exc}") from exc

    return {"message": "Merci pour ton retour !"}