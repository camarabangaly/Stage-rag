"""
diagnose_retrieval.py

Diagnostic : affiche le classement ET le score de similarité de TOUS les
chunks pour une question donnée, afin de comprendre pourquoi un document
pertinent n'est pas remonté dans le top-k.

Usage : python diagnose_retrieval.py
"""

import logging

logging.basicConfig(level=logging.ERROR)  # on masque le bruit HTTP/HF

from app.rag.vectorstore import load_vectorstore

QUESTION = "Que s'est-il passé lors de l'incident de mai 2026 ?"

vectorstore = load_vectorstore()

# similarity_search_with_score renvoie TOUS les résultats avec leur distance
# (plus le score est BAS, plus le document est proche/pertinent avec Chroma)
results = vectorstore.similarity_search_with_score(QUESTION, k=11)  # k=11 = tous nos chunks

print(f"Question : {QUESTION}\n")
print(f"{'Rang':<5}{'Score':<10}{'Source'}")
print("-" * 60)
for i, (doc, score) in enumerate(results, start=1):
    marker = " <-- devrait être en top 4" if "rapport_incident" in doc.metadata.get("source", "") else ""
    print(f"{i:<5}{score:<10.4f}{doc.metadata.get('source')}{marker}")