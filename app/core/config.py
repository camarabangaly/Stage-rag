"""
app/core/config.py

Configuration centralisée du projet, chargée depuis le fichier .env.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM (Ollama)
    ollama_model: str = "llama3.2:3b"
    ollama_base_url: str = "http://localhost:11434"

    # Embeddings
    # Modèle multilingue (bien meilleur en français que all-MiniLM-L6-v2,
    # qui est surtout entraîné sur de l'anglais). Un peu plus lourd (~470 Mo)
    # mais la qualité du retrieval en dépend directement.
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

    # Chemins
    vectordb_path: str = "./data/vectordb"
    documents_path: str = "./data/documents"

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Retrieval
    retrieval_top_k: int = 4
    # Score de distance ChromaDB (plus BAS = plus pertinent) au-delà duquel
    # un document est considéré comme non pertinent et écarté. Empêche le LLM
    # de tenter de répondre quand rien de pertinent n'a été retrouvé.
    # À ajuster si besoin : lance diagnose_retrieval.py sur une question
    # pertinente vs hors-sujet pour calibrer précisément selon ton corpus.
    relevance_score_threshold: float = 26.0

    # Authentification
    jwt_secret_key: str = "change-me-in-production-use-a-long-random-secret"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7  # 7 jours
    users_db_path: str = "./data/users.db"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


# Instance unique à importer partout dans le projet
settings = Settings()