"""Construcción y exportación del grafo interactivo."""
import textwrap
from html import escape
from pathlib import Path

import networkx as nx
from pyvis.network import Network

from .communities import Community
from .fetcher import Paper
from .relations import Relation

PALETTE = [
    "#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948",
    "#b07aa1", "#ff9da7", "#9c755f", "#1f77b4", "#8c564b", "#bcbd22",
]
KEYWORD_COLOR = "#bab0ac"
SINGLETON_COLOR = "#d0d0d0"
CITATION_COLOR = "#8e1b1b"
FULLTEXT_COLOR = "#333333"  # oscuro y discontinuo: no se confunde con los colores de comunidad


def _paper_tooltip(p: Paper, community_label: list[str] | None = None) -> str:
    abstract = textwrap.shorten(p.abstract, width=400, placeholder="…")
    return "\n".join([
        p.title,
        f"{', '.join(p.authors[:4])}{' et al.' if len(p.authors) > 4 else ''} · {p.published}",
        f"Categorías: {', '.join(p.categories)}",
        *([f"Comunidad {p.community + 1}: {', '.join(community_label)}"] if community_label else []),
        *([f"Relevancia para el tema: {p.relevance:.2f}"] if p.relevance is not None else []),
        *([f"Citado {p.cited_by_count} veces (OpenAlex)"] if p.cited_by_count is not None else []),
        f"Keywords: {', '.join(p.keywords)}",
        "",
        textwrap.fill(abstract, width=80),
    ])


def _relation_tooltip(r: Relation) -> str:
    lines = [f"Similitud: {r.similarity:.2f}"]
    if r.shared_keywords:
        lines.append(f"Keywords: {', '.join(r.shared_keywords)}")
    if r.shared_categories:
        lines.append(f"Categorías: {', '.join(r.shared_categories)}")
    if r.shared_authors:
        lines.append(f"Autores: {', '.join(r.shared_authors)}")
    for citing in r.citing:
        cited = r.target if citing == r.source else r.source
        lines.append(f"Cita: {citing} → {cited}")
    if r.coupling:
        lines.append(f"Referencias compartidas: {r.coupling}")
    if r.fulltext_similarity is not None:
        origin = " (arista detectada solo con texto completo)" if r.via_fulltext else ""
        lines.append(f"Texto completo (Chamfer): {r.fulltext_similarity:.2f}{origin}")
        for k, ev in enumerate(r.evidence, 1):
            lines += [
                "",
                f"Pasajes más parecidos #{k} (similitud {ev['similarity']:.2f}):",
                textwrap.fill("A: " + textwrap.shorten(ev["a"], width=240, placeholder="…"), width=80),
                textwrap.fill("B: " + textwrap.shorten(ev["b"], width=240, placeholder="…"), width=80),
            ]
    return "\n".join(lines)


def build_graph(
    papers: list[Paper],
    relations: list[Relation],
    concepts: dict[str, set[str]],
    communities: list[Community] | None = None,
    color_by: str = "community",
    show_keywords: bool = True,
    max_keyword_nodes: int = 15,
    max_edge_labels: int = 40,
) -> tuple[nx.Graph, list[tuple[str, str]]]:
    """Grafo con nodos paper y, opcionalmente, nodos keyword compartidos (bipartito).

    color_by="community" colorea por subtema detectado (las comunidades de un solo
    paper van en gris); "category", por categoría principal de arXiv.
    Devuelve el grafo y la leyenda como pares (color, texto).
    """
    G = nx.Graph()
    labels = {c.index: c.label for c in communities or []}
    if color_by == "community" and communities:
        sizes = {c.index: len(c.members) for c in communities}
        color_of = {
            p.id: PALETTE[p.community % len(PALETTE)] if sizes[p.community] > 1 else SINGLETON_COLOR
            for p in papers
        }
        legend = [
            (PALETTE[c.index % len(PALETTE)], f"{len(c.members)} papers · {', '.join(c.label) or 'sin keywords comunes'}")
            for c in communities if len(c.members) > 1
        ]
        if any(len(c.members) == 1 for c in communities):
            legend.append((SINGLETON_COLOR, "papers sin comunidad"))
    else:
        categories = list(dict.fromkeys(p.primary_category for p in papers))
        cat_color = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(categories)}
        color_of = {p.id: cat_color[p.primary_category] for p in papers}
        legend = [(cat_color[c], c) for c in categories]

    for p in papers:
        G.add_node(
            p.id,
            label=textwrap.shorten(p.title, width=40, placeholder="…"),
            title=_paper_tooltip(p, labels.get(p.community)),
            color=color_of[p.id],
            shape="dot",
            size=25,
        )

    show_labels = len(relations) <= max_edge_labels  # con cientos de aristas, las etiquetas tapan el grafo
    for r in relations:
        # Las aristas rescatadas por el texto completo se dibujan aparte (color propio y
        # grosor según Chamfer): su similitud de abstract queda, por definición, bajo θ.
        sim = r.fulltext_similarity if r.via_fulltext else r.similarity
        color = CITATION_COLOR if r.citing else FULLTEXT_COLOR if r.via_fulltext else "#666666"
        G.add_edge(
            r.source,
            r.target,
            title=_relation_tooltip(r),
            weight=1 + 8 * max(sim, 0),  # pyvis.from_nx traduce `weight` a grosor
            label=(f"{sim:.2f}" + (" (texto)" if r.via_fulltext else "")) if show_labels else "",
            color=color,
            dashes=r.via_fulltext and not r.citing,
            citing=r.citing,
            kind="citation" if r.citing else "fulltext" if r.via_fulltext else "paper",
        )
    if any(r.via_fulltext for r in relations):
        legend.append((FULLTEXT_COLOR, "- - - arista detectada con texto completo"))
    if any(r.citing for r in relations):
        legend.append((CITATION_COLOR, "→ cita (del que cita al citado)"))

    if show_keywords:
        # Solo keywords que aparecen en 2+ papers (son las que explican conexiones),
        # y como mucho `max_keyword_nodes`, las más compartidas.
        counts: dict[str, list[str]] = {}
        for pid, kws in concepts.items():
            for kw in kws:
                counts.setdefault(kw, []).append(pid)
        shared = sorted(((kw, pids) for kw, pids in counts.items() if len(pids) >= 2),
                        key=lambda t: (-len(t[1]), t[0]))[:max_keyword_nodes]
        for kw, pids in shared:
            node_id = f"kw::{kw}"
            G.add_node(node_id, label=kw, title=f"Keyword compartida por {len(pids)} papers",
                       color=KEYWORD_COLOR, shape="diamond", size=10)
            for pid in pids:
                G.add_edge(node_id, pid, color=KEYWORD_COLOR, weight=1, dashes=True, kind="keyword")
        if shared:
            legend.append((KEYWORD_COLOR, "◆ keyword compartida"))

    # Flechas de cita: el grafo es no dirigido, así que la orientación de cada arista
    # la decide el orden en que networkx la recorre (el mismo que usa pyvis.from_nx).
    for u, v, data in G.edges(data=True):
        citing = data.pop("citing", None) or []
        if citing:
            data["arrows"] = ",".join(
                (["to"] if u in citing else []) + (["from"] if v in citing else [])
            )

    return G, legend


def _legend_html(legend: list[tuple[str, str]]) -> str:
    items = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px;margin:2px 10px">'
        f'<span style="width:12px;height:12px;border-radius:50%;background:{color};display:inline-block"></span>'
        f"{escape(text)}</span>"
        for color, text in legend
    )
    return f'<div style="font-family:sans-serif;font-size:13px;text-align:center;margin:0 16px 8px">{items}</div>'


def export_html(G: nx.Graph, path: Path, heading: str, legend: list[tuple[str, str]] | None = None) -> Path:
    # El `heading` de pyvis 0.3.2 se renderiza duplicado; lo insertamos a mano.
    # in_line: vis.js va dentro del HTML, así el grafo se abre sin conexión o enviado por correo.
    net = Network(height="800px", width="100%", cdn_resources="in_line", bgcolor="#ffffff")
    net.from_nx(G)
    net.barnes_hut(gravity=-8000, spring_length=200)
    html = net.generate_html().replace(
        "<body>",
        f'<body>\n<h2 style="font-family:sans-serif;text-align:center;margin:8px 0">{escape(heading)}</h2>'
        + (_legend_html(legend) if legend else ""),
        1,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    # Escritura propia en UTF-8: write_html usa la codificación del sistema
    # y en Windows falla con nombres de autor con acentos.
    path.write_text(html, encoding="utf-8")
    return path
