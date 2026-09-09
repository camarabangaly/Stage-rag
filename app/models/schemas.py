"""
app/models/schemas.py

Schémas Pydantic utilisés par l'API pour valider les requêtes entrantes
et structurer les réponses sortantes.
"""

from typing import Literal

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        description="Question posée en langage naturel par l'utilisateur",
        examples=["Quelle est la politique de télétravail ?"],
    )
    history: list[ChatTurn] = Field(
        default_factory=list,
        description="Historique de la conversation (tours précédents), pour le contexte multi-tour",
    )


class SourceItem(BaseModel):
    source: str = Field(..., description="Nom du fichier source")
    doc_type: str = Field(..., description="Type de document (pdf, docx, confluence, jira_export)")
    extract: str = Field(..., description="Extrait du contenu utilisé pour générer la réponse")


class AskResponse(BaseModel):
    answer: str = Field(..., description="Réponse générée par le LLM")
    sources: list[SourceItem] = Field(
        default_factory=list,
        description="Liste des documents sources ayant servi à générer la réponse",
    )


class UploadResponse(BaseModel):
    filename: str
    doc_type: str
    chunks_indexed: int
    message: str


class CatchupRequest(BaseModel):
    start_date: str = Field(..., description="Date de début de l'absence, format YYYY-MM-DD")
    end_date: str = Field(..., description="Date de fin de l'absence, format YYYY-MM-DD")


class CatchupDocument(BaseModel):
    source: str
    document_date: str
    doc_type: str


class CatchupResponse(BaseModel):
    summary: str
    documents_covered: list[CatchupDocument]


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: Literal["up", "down"]


class HealthResponse(BaseModel):
    status: str
    ollama_model: str
    documents_indexed: bool