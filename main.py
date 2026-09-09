"""
main.py

Point d'entrée de l'API FastAPI du chatbot RAG interne TechNova.

Lancement :
    uvicorn main:app --reload
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.rag.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Charge le pipeline RAG (embeddings + vectorstore + LLM) une seule fois
    au démarrage de l'API, et le rend disponible via app.state.pipeline.
    """
    logger.info("Chargement du pipeline RAG...")
    app.state.pipeline = RAGPipeline()
    logger.info("Pipeline RAG prêt.")
    yield
    logger.info("Arrêt de l'API.")


app = FastAPI(
    title="TechNova Knowledge Assistant",
    description="Chatbot RAG interne pour interroger les connaissances de l'entreprise",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS : autorise un futur frontend (React, etc.) à appeler l'API depuis un autre port.
# À restreindre à des origines précises en production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
def root():
    return {"message": "TechNova Knowledge Assistant API — voir /docs pour la documentation interactive."}