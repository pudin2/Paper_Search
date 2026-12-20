"""Detección de comunidades (subtemas) en el grafo de papers."""
from collections import Counter
from dataclasses import dataclass

import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity

from .fetcher import Paper
from .relations import Relation


@dataclass
class Community:
    index: int            # 0 = la más grande
    members: list[str]    # ids de papers
    label: list[str]      # keywords más características


def _edge_weight(r: Relation) -> float:
    sim = r.fulltext_similarity if r.via_fulltext else r.similarity
    return max(sim, 0.01)  # aristas solo por autores pueden tener similitud ≈ 0


def detect_communities(
    papers: list[Paper],
    relations: list[Relation],
    concepts: dict[str, set[str]],
    resolution: float = 1.0,
    seed: int = 42,
    label_size: int = 3,
) -> tuple[list[Community], float]:
    """Particiona los papers maximizando la modularidad (Louvain) del grafo ponderado.

    Rellena `paper.community` y devuelve las comunidades, de mayor a menor, junto
    con la modularidad Q de la partición. `seed` fija el resultado: Louvain es
    aleatorio y sin semilla dos ejecuciones iguales podrían colorear distinto.
    """
    G = nx.Graph()
    G.add_nodes_from(p.id for p in papers)
    for r in relations:
        G.add_edge(r.source, r.target, weight=_edge_weight(r))

    parts = louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    parts = sorted(parts, key=lambda c: (-len(c), min(c)))
    q = modularity(G, parts, weight="weight") if G.number_of_edges() else 0.0

    by_id = {p.id: p for p in papers}
    overall = Counter(kw for p in papers for kw in concepts[p.id])
    communities = []
    for idx, members in enumerate(parts):
        for pid in members:
            by_id[pid].community = idx
        communities.append(Community(idx, sorted(members), _label(members, concepts, overall, label_size)))
    return communities, q


def _label(members: set[str], concepts: dict[str, set[str]], overall: Counter, size: int) -> list[str]:
    """Keywords frecuentes dentro de la comunidad y raras fuera (estilo c-TF-IDF).

    puntuación = n_c · (n_c / n), con n_c los papers de la comunidad que la
    contienen y n los de todo el grafo: "antifragility", presente en todas las
    comunidades, pierde frente a una keyword exclusiva de una.
    """
    inside = Counter(kw for pid in members for kw in concepts[pid])
    min_count = 2 if len(members) > 2 else 1
    scored = [(n_c * n_c / overall[kw], kw) for kw, n_c in inside.items() if n_c >= min_count]
    return [kw for _, kw in sorted(scored, key=lambda t: (-t[0], t[1]))[:size]]
