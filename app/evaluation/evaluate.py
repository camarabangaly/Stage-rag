"""
app/evaluation/evaluate.py

Évalue automatiquement la qualité du pipeline RAG sur un jeu de test annoté
(data/eval/eval_dataset.json) et produit un rapport avec :
- taux de succès du retrieval (le bon document source est-il utilisé ?)
- couverture des mots-clés attendus dans la réponse générée
- précision des refus (questions hors base de connaissances)
- latence moyenne
- répartition des scores par niveau de difficulté (easy / hard)

Usage :
    python -m app.evaluation.evaluate
"""

import json
import time
import logging
from pathlib import Path
from statistics import mean

from app.rag.pipeline import RAGPipeline

logging.basicConfig(level=logging.WARNING)  # on masque le bruit HTTP/HF pendant l'éval

EVAL_DATASET_PATH = Path("data/eval/eval_dataset.json")
RESULTS_PATH = Path("data/eval/eval_results.json")

REFUSAL_MARKER = "je ne trouve pas cette information"


def load_dataset() -> list[dict]:
    with open(EVAL_DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)["cases"]


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    """Fraction des mots-clés attendus effectivement présents dans la réponse."""
    if not keywords:
        return 1.0
    answer_lower = answer.lower()
    found = sum(1 for kw in keywords if kw.lower() in answer_lower)
    return found / len(keywords)


def check_retrieval_hit(case: dict, sources_used: list[str]) -> bool | None:
    """
    Supporte deux formats :
    - "expected_source": un seul fichier attendu
    - "expected_sources": une liste (hit si AU MOINS un des documents est utilisé,
      pertinent pour les questions qui croisent plusieurs sources)
    """
    if case.get("expected_sources"):
        return any(src in sources_used for src in case["expected_sources"])
    if case.get("expected_source"):
        return case["expected_source"] in sources_used
    return None


def evaluate_case(pipeline: RAGPipeline, case: dict) -> dict:
    start = time.time()
    result = pipeline.answer(case["question"])
    elapsed = time.time() - start

    answer = result["answer"]
    sources_used = [s["source"] for s in result["sources"]]
    is_refusal = REFUSAL_MARKER in answer.lower()

    if case.get("expects_refusal"):
        refusal_correct = is_refusal
        retrieval_hit = None
        kw_score = None
    else:
        refusal_correct = not is_refusal
        retrieval_hit = check_retrieval_hit(case, sources_used)
        kw_score = keyword_coverage(answer, case.get("expected_keywords", []))

    return {
        "id": case["id"],
        "difficulty": case.get("difficulty", "easy"),
        "question": case["question"],
        "note": case.get("note", ""),
        "answer": answer,
        "sources_used": sources_used,
        "expects_refusal": case.get("expects_refusal", False),
        "refusal_detected": is_refusal,
        "refusal_correct": refusal_correct,
        "retrieval_hit": retrieval_hit,
        "keyword_coverage": kw_score,
        "latency_seconds": round(elapsed, 2),
    }


def summarize(results: list[dict]) -> dict:
    retrieval_results = [r["retrieval_hit"] for r in results if r["retrieval_hit"] is not None]
    keyword_results = [r["keyword_coverage"] for r in results if r["keyword_coverage"] is not None]
    refusal_correct_results = [r["refusal_correct"] for r in results]
    latencies = [r["latency_seconds"] for r in results]

    return {
        "total_cases": len(results),
        "retrieval_hit_rate": round(mean(retrieval_results), 3) if retrieval_results else None,
        "avg_keyword_coverage": round(mean(keyword_results), 3) if keyword_results else None,
        "refusal_accuracy": round(mean(refusal_correct_results), 3),
        "avg_latency_seconds": round(mean(latencies), 2),
    }


def run_evaluation():
    print("Chargement du pipeline RAG...")
    pipeline = RAGPipeline()
    cases = load_dataset()

    print(f"\nÉvaluation sur {len(cases)} cas de test...\n")
    results = []
    for i, case in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] {case['question']}")
        results.append(evaluate_case(pipeline, case))

    # ---- Affichage détaillé ----
    print("\n" + "=" * 70)
    print("RÉSULTATS DÉTAILLÉS")
    print("=" * 70)
    for r in results:
        ok = r["refusal_correct"] and (r["retrieval_hit"] is not False)
        status = "✓" if ok else "✗"
        tag = f"[{r['difficulty'].upper()}]"
        print(f"\n{status} {tag} [{r['id']}] {r['question']}")
        if r["note"]:
            print(f"    Note : {r['note']}")
        print(f"    Latence : {r['latency_seconds']}s")
        if r["retrieval_hit"] is not None:
            print(f"    Bon document retrouvé : {r['retrieval_hit']}")
        if r["keyword_coverage"] is not None:
            print(f"    Couverture mots-clés : {r['keyword_coverage'] * 100:.0f}%")
        if r["expects_refusal"]:
            print(f"    Refus attendu, détecté : {r['refusal_detected']}")

    # ---- Résumé global ----
    summary = summarize(results)
    easy_results = [r for r in results if r["difficulty"] == "easy"]
    hard_results = [r for r in results if r["difficulty"] == "hard"]
    summary_easy = summarize(easy_results) if easy_results else None
    summary_hard = summarize(hard_results) if hard_results else None

    def print_summary(title, s):
        print(f"\n--- {title} ---")
        print(f"Cas de test               : {s['total_cases']}")
        if s["retrieval_hit_rate"] is not None:
            print(f"Taux de succès retrieval  : {s['retrieval_hit_rate'] * 100:.0f}%")
        if s["avg_keyword_coverage"] is not None:
            print(f"Couverture mots-clés moy. : {s['avg_keyword_coverage'] * 100:.0f}%")
        print(f"Précision des refus       : {s['refusal_accuracy'] * 100:.0f}%")
        print(f"Latence moyenne           : {s['avg_latency_seconds']}s")

    print("\n" + "=" * 70)
    print("RÉSUMÉ")
    print("=" * 70)
    print_summary("Ensemble du jeu de test", summary)
    if summary_easy:
        print_summary("Cas faciles (easy)", summary_easy)
    if summary_hard:
        print_summary("Cas difficiles (hard)", summary_hard)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary_overall": summary,
                "summary_easy": summary_easy,
                "summary_hard": summary_hard,
                "details": results,
            },
            f, ensure_ascii=False, indent=2,
        )
    print(f"\nRésultats complets sauvegardés dans : {RESULTS_PATH}")


if __name__ == "__main__":
    run_evaluation()