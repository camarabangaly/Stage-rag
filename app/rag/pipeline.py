"""
app/rag/pipeline.py

Pipeline RAG complet, avec support du contexte multi-tour :
- reformule la question en question autonome si un historique existe
  (query condensation), pour que le retrieval reste pertinent sur des
  questions de suivi ("et pour les cadres ?")
- récupère les chunks pertinents dans ChromaDB
- génère la réponse en tenant compte de l'historique de conversation
"""

import logging

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama

from app.core.config import settings
from app.rag.vectorstore import load_vectorstore
from app.services.document_loader import date_str_to_int

logger = logging.getLogger(__name__)


SYSTEM_PROMPT_TEMPLATE = """Tu es l'assistant interne de connaissances de l'entreprise TechNova.

Règles impératives :
1. Réponds UNIQUEMENT à partir du contexte fourni ci-dessous.
2. Si le contexte ne contient pas l'information demandée, dis clairement
   "Je ne trouve pas cette information dans la base de connaissances."
   Ne devine jamais et n'invente jamais de réponse.
3. Réponds en français, de façon claire et concise.
4. Base-toi sur les faits du contexte, ne les reformule pas de façon approximative.
5. L'historique de conversation ci-dessous sert UNIQUEMENT à comprendre le sens
   grammatical des questions de suivi (ex: "et pour les cadres ?"). Il ne
   t'autorise JAMAIS à répondre à une question générale, à faire la conversation,
   ou à sortir du cadre de la base de connaissances TechNova — même si un
   échange précédent semblait plus permissif. Applique les règles 1 à 4 de façon
   stricte et identique à CHAQUE nouvelle question, indépendamment du ton ou du
   contenu des réponses précédentes dans cette même conversation.
6. Une question de culture générale (géographie, actualité, calcul...), un
   message de politesse ("salut", "merci"), ou toute question sans lien avec
   TechNova doit recevoir la réponse de la règle 2, jamais une réponse générale.

Contexte disponible :
{context}
"""

CONDENSE_SYSTEM_PROMPT = """Tu reformules la dernière question d'un utilisateur en une
question autonome et complète, compréhensible sans l'historique de conversation.

Règles :
- Ne réponds JAMAIS à la question, reformule-la uniquement.
- Si la question est déjà autonome et claire, renvoie-la telle quelle.
- Si le message n'est pas une vraie question (salutation, remerciement, message
  vague comme "salut" ou "ok"), renvoie-le strictement tel quel, sans y ajouter
  de contenu, de réponse ou d'interprétation.
- Garde la reformulation courte, en français.
- Ne réponds qu'avec la question reformulée (ou le message d'origine), sans
  aucun autre texte, explication ou réponse."""


def _format_context(chunks: list[Document]) -> str:
    """Assemble les chunks récupérés en un bloc de contexte texte,
    en indiquant la source de chaque extrait."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source", "source inconnue")
        blocks.append(f"[Extrait {i} — source : {source}]\n{chunk.page_content}")
    return "\n\n".join(blocks)


def _history_to_messages(history: list[dict]) -> list:
    """Convertit une liste de tours [{role, content}, ...] en messages LangChain."""
    messages = []
    for turn in history:
        role = turn.get("role")
        content = turn.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


class RAGPipeline:
    """Encapsule le vector store et le LLM pour répondre aux questions,
    avec support du contexte multi-tour."""

    # Nombre max de tours d'historique pris en compte (pour ne pas saturer
    # le contexte du LLM avec une conversation trop longue)
    MAX_HISTORY_TURNS = 6

    def __init__(self):
        self.vectorstore = load_vectorstore()
        self.llm = ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0.1,
        )

    def retrieve(self, question: str) -> list[Document]:
        """
        Récupère les chunks les plus pertinents pour la question, en écartant
        ceux dont le score de distance dépasse le seuil de pertinence.
        Sert de verrou technique contre les hallucinations : si rien n'est
        vraiment pertinent, le LLM ne voit aucun contexte et ne peut donc
        pas être tenté de répondre depuis ses propres connaissances générales.
        """
        scored_results = self.vectorstore.similarity_search_with_score(
            question, k=settings.retrieval_top_k
        )
        relevant = [doc for doc, score in scored_results if score <= settings.relevance_score_threshold]

        if len(relevant) < len(scored_results):
            logger.info(
                "%d/%d chunks écartés (score > %.1f) pour la question : '%s'",
                len(scored_results) - len(relevant), len(scored_results),
                settings.relevance_score_threshold, question,
            )
        return relevant

    def _condense_question(self, question: str, history: list[dict]) -> str:
        """
        Si un historique existe, reformule la question en question autonome
        pour que le retrieval sémantique reste pertinent sur les questions
        de suivi. Sans historique, retourne la question telle quelle.
        """
        if not history:
            return question

        messages = [SystemMessage(content=CONDENSE_SYSTEM_PROMPT)]
        messages.extend(_history_to_messages(history[-self.MAX_HISTORY_TURNS:]))
        messages.append(HumanMessage(content=f"Question à reformuler : {question}"))

        try:
            result = self.llm.invoke(messages)
            standalone = result.content.strip()
            logger.info("Question reformulée : '%s' -> '%s'", question, standalone)
            return standalone if standalone else question
        except Exception:
            logger.exception("Échec de la reformulation, utilisation de la question brute.")
            return question

    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        """
        Répond à une question en s'appuyant sur les documents indexés et
        sur l'historique de conversation pour le contexte multi-tour.

        history : liste de tours [{"role": "user"|"assistant", "content": "..."}]
        """
        history = history or []

        standalone_question = self._condense_question(question, history)
        chunks = self.retrieve(standalone_question)

        if not chunks:
            return {
                "answer": "Je ne trouve pas cette information dans la base de connaissances.",
                "sources": [],
            }

        context = _format_context(chunks)

        messages = [SystemMessage(content=SYSTEM_PROMPT_TEMPLATE.format(context=context))]
        messages.extend(_history_to_messages(history[-self.MAX_HISTORY_TURNS:]))
        messages.append(HumanMessage(content=question))

        result = self.llm.invoke(messages)
        answer_text = result.content

        sources = [
            {
                "source": chunk.metadata.get("source"),
                "doc_type": chunk.metadata.get("doc_type"),
                "extract": chunk.page_content[:200],
            }
            for chunk in chunks
        ]

        return {"answer": answer_text, "sources": sources}


    def answer_stream(self, question: str, history: list[dict] | None = None):
        """
        Version en streaming de answer() : produit d'abord un événement
        contenant les sources, puis les tokens de la réponse au fur et à
        mesure de leur génération, puis un événement final "done".

        Chaque élément produit est un dict :
        - {"type": "sources", "sources": [...]}
        - {"type": "token", "text": "..."}
        - {"type": "done"}
        """
        history = history or []

        standalone_question = self._condense_question(question, history)
        chunks = self.retrieve(standalone_question)

        if not chunks:
            yield {"type": "sources", "sources": []}
            yield {"type": "token", "text": "Je ne trouve pas cette information dans la base de connaissances."}
            yield {"type": "done"}
            return

        sources = [
            {
                "source": chunk.metadata.get("source"),
                "doc_type": chunk.metadata.get("doc_type"),
                "extract": chunk.page_content[:200],
            }
            for chunk in chunks
        ]
        yield {"type": "sources", "sources": sources}

        context = _format_context(chunks)
        messages = [SystemMessage(content=SYSTEM_PROMPT_TEMPLATE.format(context=context))]
        messages.extend(_history_to_messages(history[-self.MAX_HISTORY_TURNS:]))
        messages.append(HumanMessage(content=question))

        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield {"type": "token", "text": chunk.content}

        yield {"type": "done"}

    def catchup(self, start_date: str, end_date: str) -> dict:
        """
        Récupère TOUS les documents publiés entre deux dates (pas une
        recherche par similarité sémantique, un filtre exhaustif) et
        demande au LLM d'en produire un résumé chronologique structuré.

        Utilisé pour la fonctionnalité "Rattrapage" : un collaborateur
        revenant d'absence peut ainsi retrouver rapidement ce qu'il a manqué.
        """
        start_int = date_str_to_int(start_date)
        end_int = date_str_to_int(end_date)
        filter_dict = {
            "$and": [
                {"document_date": {"$gte": start_int}},
                {"document_date": {"$lte": end_int}},
            ]
        }

        raw = self.vectorstore.get(where=filter_dict)
        texts = raw.get("documents", []) or []
        metadatas = raw.get("metadatas", []) or []

        if not texts:
            return {
                "summary": "Aucun document trouvé pour cette période.",
                "documents_covered": [],
            }

        def format_date_int(date_int) -> str:
            """Reconvertit un entier AAAAMMJJ en 'YYYY-MM-DD' lisible pour l'affichage."""
            s = str(date_int)
            if len(s) == 8:
                return f"{s[0:4]}-{s[4:6]}-{s[6:8]}"
            return "date inconnue"

        # Regroupe les chunks par document source pour un prompt plus lisible
        grouped: dict[str, dict] = {}
        for text, meta in zip(texts, metadatas):
            source = meta.get("source", "source inconnue")
            entry = grouped.setdefault(source, {
                "date": meta.get("document_date", 0),
                "doc_type": meta.get("doc_type", ""),
                "chunks": [],
            })
            entry["chunks"].append(text)

        context_blocks = []
        documents_covered = []
        for source, info in sorted(grouped.items(), key=lambda kv: kv[1]["date"]):
            content = "\n".join(info["chunks"])
            readable_date = format_date_int(info["date"])
            context_blocks.append(f"[{readable_date} — {source}]\n{content}")
            documents_covered.append({
                "source": source,
                "document_date": readable_date,
                "doc_type": info["doc_type"],
            })
        context = "\n\n".join(context_blocks)

        prompt = f"""Tu es l'assistant interne de TechNova. Un collaborateur revient d'une absence
du {start_date} au {end_date} et veut un résumé de ce qu'il a manqué.

Voici les documents et comptes-rendus publiés pendant cette période :

{context}

Rédige un résumé clair et structuré, par ordre chronologique et avec des puces,
des informations importantes que ce collaborateur doit connaître.
Réponds en français. Ne mentionne que des faits présents dans les documents ci-dessus,
n'invente rien."""

        result = self.llm.invoke([HumanMessage(content=prompt)])

        return {
            "summary": result.content,
            "documents_covered": documents_covered,
        }


if __name__ == "__main__":
    # Test rapide multi-tour : python -m app.rag.pipeline
    logging.basicConfig(level=logging.WARNING)

    pipeline = RAGPipeline()
    history = []

    turns = [
        "Quelle est la politique de télétravail ?",
        "Et qui doit valider les jours de télétravail ?",
    ]

    for q in turns:
        print(f"\n{'=' * 60}")
        print(f"Question : {q}")
        print("=" * 60)
        result = pipeline.answer(q, history=history)
        print("Réponse :", result["answer"])
        print("\nSources utilisées :")
        for s in result["sources"]:
            print(f"  - {s['source']} ({s['doc_type']})")

        # Met à jour l'historique pour le prochain tour
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": result["answer"]})