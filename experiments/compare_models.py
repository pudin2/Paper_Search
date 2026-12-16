"""Compara modelos de embeddings midiendo cuánto concuerda su similitud con las citas.

Uso (con un run ya hecho por main.py):
    python experiments/compare_models.py output/<run>/ [output/<otro_run>/ ...]

Para cada run lee papers.json, consulta las referencias en OpenAlex (o la caché)
y calcula, para cada modelo, el AUC de la similitud de abstracts como detector
de pares relacionados (cita o ≥1 referencia común) y la precisión de un grafo
k-NN con k = 4. El resultado se guarda en output/experiments/.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from src.citations import citation_matrices, fetch_citations  # noqa: E402
from src.evaluation import evaluate  # noqa: E402
from src.fetcher import Paper  # noqa: E402
from src.relations import compute_relations, similarity_matrix  # noqa: E402

MODELS = {
    "all-MiniLM-L6-v2": "general, pequeño (el actual)",
    "all-mpnet-base-v2": "general, grande",
    "BAAI/bge-small-en-v1.5": "general, pequeño, 512 tokens",
    "sentence-transformers/allenai-specter": "artículos científicos (entrenado con citas)",
}
K = 4


def main(run_dirs: list[str]) -> None:
    datasets = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        papers = [Paper(**d) for d in json.loads((run_dir / "papers.json").read_text(encoding="utf-8"))]
        topic = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["topic"]
        cites, coupling, has_refs = citation_matrices(papers, fetch_citations(papers))
        datasets.append((topic, papers, cites, coupling, has_refs))
        print(f"{topic}: {len(papers)} papers, {sum(has_refs)} con referencias")

    results = []
    for name, description in MODELS.items():
        print(f"\nModelo {name} ({description})...")
        model = SentenceTransformer(name)
        for topic, papers, cites, coupling, has_refs in datasets:
            sims = similarity_matrix(papers, model)
            concepts = {p.id: set() for p in papers}
            edges = compute_relations(papers, sims, concepts, mode="knn", k=K, min_sim=-1.0)
            ev = evaluate(papers, sims, edges, cites, coupling, has_refs, levels=(1,))
            e = ev["levels"]["1"]
            row = {
                "model": name,
                "topic": topic,
                "auc": e.get("auc"),
                "auc_ci95": e.get("auc_ci95"),
                "knn_precision": e.get("similarity_edges", {}).get("precision"),
                "knn_lift": e.get("similarity_edges", {}).get("lift"),
                "spearman_coupling": ev.get("spearman_coupling"),
                "positives": e["positives"],
                "evaluable_pairs": ev["evaluable_pairs"],
            }
            results.append(row)
            print(f"  {topic}: AUC {row['auc']} {row['auc_ci95']}, precisión k-NN {row['knn_precision']} (×{row['knn_lift']})")

    out_dir = Path(__file__).resolve().parent.parent / "output" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"compare_models_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"k": K, "models": MODELS, "results": results}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\nResultados: {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
