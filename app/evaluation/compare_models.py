"""
app/evaluation/compare_models.py

Compare la latence et la qualité de plusieurs modèles Ollama sur le même
jeu de test d'évaluation, pour objectiver le compromis vitesse/qualité
(ex: llama3.2:3b vs llama3.2:1b).

Usage :
    python -m app.evaluation.compare_models
    python -m app.evaluation.compare_models --models llama3.2:3b llama3.2:1b

Prérequis : les modèles comparés doivent être déjà téléchargés via
`ollama pull <modèle>`.
"""

import argparse
import logging
from statistics import mean

from app.core.config import settings
from app.rag.pipeline import RAGPipeline
from app.evaluation.evaluate import load_dataset, evaluate_case, summarize

logging.basicConfig(level=logging.WARNING)


def run_comparison(model_names: list[str]):
    cases = load_dataset()
    all_results = {}

    for model_name in model_names:
        print(f"\n{'=' * 70}")
        print(f"Modèle : {model_name}")
        print("=" * 70)

        # On force temporairement le modèle utilisé par le pipeline
        settings.ollama_model = model_name
        pipeline = RAGPipeline()

        results = []
        for i, case in enumerate(cases, start=1):
            print(f"  [{i}/{len(cases)}] {case['question'][:60]}...")
            results.append(evaluate_case(pipeline, case))

        all_results[model_name] = summarize(results)

    # ---- Tableau comparatif ----
    print("\n" + "=" * 70)
    print("COMPARAISON")
    print("=" * 70)
    header = f"{'Métrique':<30}" + "".join(f"{m:<20}" for m in model_names)
    print(header)
    print("-" * len(header))

    def row(label, key, as_pct=False):
        values = []
        for m in model_names:
            v = all_results[m].get(key)
            if v is None:
                values.append("N/A")
            elif as_pct:
                values.append(f"{v * 100:.0f}%")
            else:
                values.append(f"{v}")
        print(f"{label:<30}" + "".join(f"{v:<20}" for v in values))

    row("Taux de succès retrieval", "retrieval_hit_rate", as_pct=True)
    row("Couverture mots-clés", "avg_keyword_coverage", as_pct=True)
    row("Précision des refus", "refusal_accuracy", as_pct=True)
    row("Latence moyenne (s)", "avg_latency_seconds")

    # Gain de vitesse relatif par rapport au premier modèle listé (référence)
    if len(model_names) > 1:
        ref = model_names[0]
        ref_latency = all_results[ref]["avg_latency_seconds"]
        print(f"\nGain de vitesse par rapport à {ref} :")
        for m in model_names[1:]:
            latency = all_results[m]["avg_latency_seconds"]
            speedup = ref_latency / latency if latency else float("inf")
            print(f"  {m} : {speedup:.2f}x plus rapide")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare plusieurs modèles Ollama sur le jeu de test.")
    parser.add_argument(
        "--models", nargs="+", default=["llama3.2:3b", "llama3.2:1b"],
        help="Liste des modèles Ollama à comparer (doivent déjà être téléchargés via 'ollama pull').",
    )
    args = parser.parse_args()
    run_comparison(args.models)