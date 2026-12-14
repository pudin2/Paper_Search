"""Busca artículos de arXiv sobre un topic y genera un grafo de sus relaciones.

Edita los parámetros de la sección CONFIGURACIÓN y ejecuta el archivo
(F5 en Spyder, o `python main.py`).
"""
import json
import time
import webbrowser
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import requests
from sentence_transformers import SentenceTransformer

from src.citations import add_citation_relations, citation_matrices, fetch_citations
from src.communities import detect_communities
from src.evaluation import evaluate, summary_lines
from src.fetcher import ArxivRateLimited, search_papers
from src.fulltext import add_fulltext_relations
from src.graph import build_graph, export_html
from src.keywords import extract_keywords
from src.ranking import rerank
from src.relations import compute_relations, merge_keywords, similarity_matrix
from src.text import slugify

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
TOPIC = "stochastic inference"   # Tema a buscar en arXiv
NUM_PAPERS = 60                    # Número de artículos a analizar
CANDIDATE_POOL = 60               # Artículos que se piden a arXiv antes de quedarse con
                                  # los NUM_PAPERS más cercanos al tema por significado

# --- Aristas por similitud ---
EDGE_MODE = "knn"                 # "knn": cada paper se une a sus K_NEIGHBORS más parecidos
                                  #   (densidad estable con cualquier tema y tamaño)
                                  # "threshold": arista si similitud >= SIM_THRESHOLD (modo original)
K_NEIGHBORS = 4                   # Vecinos por paper en modo knn
MIN_SIMILARITY = 0.25             # En modo knn, nunca unir papers por debajo de esta similitud
SIM_THRESHOLD = 0.4               # Solo modo threshold

KEYWORDS_PER_PAPER = 8            # Máximo de keywords extraídas por paper
KEYWORD_MERGE_THRESHOLD = 0.85    # Similitud para tratar dos keywords como la misma

# --- Texto completo para pares dudosos ---
USE_FULLTEXT = True               # Revisar con el texto completo los pares que se quedaron fuera por poco
FULLTEXT_EXTRA_NEIGHBORS = 2      # Modo knn: se revisan los 2 vecinos siguientes al K-ésimo
FULLTEXT_BAND = 0.10              # Modo threshold: pares con SIM_THRESHOLD - BAND <= s < SIM_THRESHOLD
FULLTEXT_THRESHOLD = 0.40         # Chamfer mínimo para crear la arista (calibrado con
                                  # "antifragility in oscillators")
FULLTEXT_MAX_PER_PAPER = 1        # Aristas de texto completo que puede ganar cada paper

# --- Citas (OpenAlex) ---
USE_CITATIONS = True              # Aristas de cita (dirigidas) y referencias compartidas
EVALUATE = True                   # Medir la similitud contra las citas (evaluation.json)
OPENALEX_API_KEY = None           # Opcional. Sin clave funciona, con un cupo diario compartido
                                  # por IP; también se lee de la variable de entorno OPENALEX_API_KEY

# --- Visualización ---
COLOR_BY = "community"            # "community" (subtemas detectados) o "category" (arXiv)
COMMUNITY_RESOLUTION = 1.0        # > 1 da más comunidades y más pequeñas; < 1, menos y más grandes
SHOW_KEYWORDS = True              # Mostrar nodos de keywords compartidas en el grafo
MAX_KEYWORD_NODES = 15            # Como mucho, las N keywords más compartidas
USE_CACHE = True                  # False = volver a consultar arXiv aunque haya caché
OPEN_BROWSER = True               # Abrir el grafo en el navegador al terminar

MODEL_NAME = "all-MiniLM-L6-v2"   # Modelo de embeddings (sentence-transformers)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
# =============================================================================


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


@contextmanager
def timed(phases: dict[str, float], name: str):
    """Guarda en phases[name] los segundos que tarda el bloque `with`."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        phases[name] = round(time.perf_counter() - t0, 2)


def main() -> None:
    started = datetime.now().astimezone()
    t_start = time.perf_counter()
    phases: dict[str, float] = {}  # segundos por etapa, se guardan en run.json
    if CANDIDATE_POOL <= NUM_PAPERS:
        print(f"Aviso: CANDIDATE_POOL ({CANDIDATE_POOL}) <= NUM_PAPERS ({NUM_PAPERS}): la reordenación "
              f"semántica no descarta nada. Prueba con CANDIDATE_POOL = {3 * NUM_PAPERS}.")

    print(f"Buscando '{TOPIC}' en arXiv...")
    with timed(phases, "arxiv_search"):
        try:
            candidates = search_papers(TOPIC, max(CANDIDATE_POOL, NUM_PAPERS), use_cache=USE_CACHE)
        except ArxivRateLimited as e:
            print(e)
            return
    if not candidates:
        print("No se encontraron artículos.")
        return

    print(f"Cargando modelo {MODEL_NAME}...")
    with timed(phases, "model_load"):
        model = SentenceTransformer(MODEL_NAME)

    print(f"Reordenando {len(candidates)} candidatos por similitud con el tema...")
    with timed(phases, "rerank"):
        papers = rerank(candidates, model, TOPIC, NUM_PAPERS)
    for i, p in enumerate(papers, 1):
        print(f"  {i}. ({p.relevance:.2f}) [{p.id}] {p.title}")

    print("Extrayendo keywords...")
    with timed(phases, "keywords"):
        extract_keywords(papers, model, top_n=KEYWORDS_PER_PAPER)
        concepts = merge_keywords(papers, model, threshold=KEYWORD_MERGE_THRESHOLD)

    print("Calculando relaciones...")
    with timed(phases, "relations"):
        sims = similarity_matrix(papers, model)
        relations = compute_relations(
            papers, sims, concepts, mode=EDGE_MODE, k=K_NEIGHBORS, min_sim=MIN_SIMILARITY,
            sim_threshold=SIM_THRESHOLD,
        )
    if USE_FULLTEXT:
        with timed(phases, "fulltext"):
            relations = add_fulltext_relations(
                papers, sims, relations, concepts, model,
                mode=EDGE_MODE, k=K_NEIGHBORS, min_sim=MIN_SIMILARITY,
                extra_neighbors=FULLTEXT_EXTRA_NEIGHBORS, sim_threshold=SIM_THRESHOLD, band=FULLTEXT_BAND,
                fulltext_threshold=FULLTEXT_THRESHOLD, max_per_paper=FULLTEXT_MAX_PER_PAPER,
            )
    evaluation = None
    if USE_CITATIONS:
        print("Consultando citas en OpenAlex...")
        with timed(phases, "citations"):
            try:
                info = fetch_citations(papers, api_key=OPENALEX_API_KEY)
            except requests.RequestException as e:
                print(f"  OpenAlex no respondió ({e}); se sigue sin citas.")
                info = None
            if info is not None:
                cites, coupling, has_refs = citation_matrices(papers, info)
                relations = add_citation_relations(papers, relations, sims, concepts, cites, coupling)
                print(f"  {sum(has_refs)}/{len(papers)} papers con referencias; "
                      f"{sum(map(sum, cites))} citas dentro del conjunto")
        if info is not None and EVALUATE:
            print("Evaluando la similitud contra las citas...")
            with timed(phases, "evaluation"):
                evaluation = evaluate(papers, sims, relations, cites, coupling, has_refs)
            print("\n".join(summary_lines(evaluation)))

    n = len(papers)
    density = len(relations) / (n * (n - 1) / 2) if n > 1 else 0.0
    print(f"  {len(relations)} aristas (densidad {density:.2f}), "
          f"{sum(r.via_fulltext for r in relations)} por texto completo")

    print("Detectando comunidades...")
    with timed(phases, "communities"):
        communities, q = detect_communities(papers, relations, concepts, resolution=COMMUNITY_RESOLUTION)
    for c in communities:
        if len(c.members) > 1:
            print(f"  C{c.index + 1} ({len(c.members)} papers): {', '.join(c.label) or '-'}")
    singletons = sum(len(c.members) == 1 for c in communities)
    print(f"  modularidad Q = {q:.2f}" + (f"; {singletons} papers sin comunidad" if singletons else ""))

    # Una carpeta por ejecución (tema + fecha): cambiar un umbral y volver a correr
    # no pisa el resultado anterior, y run.json dice con qué parámetros se obtuvo.
    run_dir = OUTPUT_DIR / f"{slugify(TOPIC)}_{started:%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with timed(phases, "graph_export"):
        G, legend = build_graph(
            papers, relations, concepts, communities,
            color_by=COLOR_BY, show_keywords=SHOW_KEYWORDS, max_keyword_nodes=MAX_KEYWORD_NODES,
        )
        html_path = export_html(G, run_dir / "grafo.html", heading=f"arXiv: {TOPIC}", legend=legend)

    total_seconds = round(time.perf_counter() - t_start, 2)

    run = {
        "topic": TOPIC,
        "date": started.isoformat(timespec="seconds"),
        "source": "arXiv",
        "candidates_fetched": len(candidates),
        "parameters": {
            "num_papers": NUM_PAPERS,
            "candidate_pool": CANDIDATE_POOL,
            "edge_mode": EDGE_MODE,
            "k_neighbors": K_NEIGHBORS,
            "min_similarity": MIN_SIMILARITY,
            "sim_threshold": SIM_THRESHOLD,
            "keywords_per_paper": KEYWORDS_PER_PAPER,
            "keyword_merge_threshold": KEYWORD_MERGE_THRESHOLD,
            "use_fulltext": USE_FULLTEXT,
            "fulltext_extra_neighbors": FULLTEXT_EXTRA_NEIGHBORS,
            "fulltext_band": FULLTEXT_BAND,
            "fulltext_threshold": FULLTEXT_THRESHOLD,
            "fulltext_max_per_paper": FULLTEXT_MAX_PER_PAPER,
            "community_resolution": COMMUNITY_RESOLUTION,
            "use_citations": USE_CITATIONS,
            "model": MODEL_NAME,
        },
        "summary": {
            "papers": n,
            "edges": len(relations),
            "density": round(density, 3),
            "fulltext_edges": sum(r.via_fulltext for r in relations),
            "citation_edges": sum(bool(r.citing) for r in relations),
            "communities": sum(len(c.members) > 1 for c in communities),
            "modularity": round(q, 3),
        },
        # Con caché (arXiv, texto completo, OpenAlex) una ejecución es mucho más rápida;
        # la primera vez en una máquina, model_load incluye la descarga del modelo.
        "timing": {
            "total_seconds": total_seconds,
            "use_cache": USE_CACHE,
            "phases_seconds": phases,
        },
    }
    write_json(run_dir / "run.json", run)
    write_json(run_dir / "papers.json", [asdict(p) for p in papers])
    write_json(run_dir / "relations.json", [asdict(r) for r in relations])
    write_json(run_dir / "communities.json", [asdict(c) for c in communities])
    files = "grafo.html, run.json, papers.json, relations.json, communities.json"
    if evaluation is not None:
        write_json(run_dir / "evaluation.json", evaluation)
        files += ", evaluation.json"

    print(f"\nTiempo total: {total_seconds:.1f} s")
    for name, secs in phases.items():
        print(f"  {name:<13} {secs:>8.2f} s")
    print(f"\nResultados en: {run_dir}\n  {files}")
    if OPEN_BROWSER:
        webbrowser.open(html_path.as_uri())


if __name__ == "__main__":
    main()
