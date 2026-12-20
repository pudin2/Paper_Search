"""Citas y referencias de los papers, desde OpenAlex.

Las citas son la única relación dirigida y la más fuerte ("A cita a B"); además,
las listas de referencias permiten medir el acoplamiento bibliográfico (cuántas
referencias comparten dos papers), una medida clásica de cercanía temática que
no depende de los embeddings. Por eso sirven también para evaluar el método.
"""
import json
import os
import re
import time
from dataclasses import dataclass, field

import requests

from .fetcher import CACHE_DIR, Paper
from .relations import Relation

OPENALEX_DIR = CACHE_DIR / "openalex"
API_URL = "https://api.openalex.org/works"
FIELDS = "id,doi,publication_year,cited_by_count,referenced_works,ids"
USER_AGENT = "Motor_Busqueda/0.1 (research prototype)"
BATCH = 25  # papers por petición (hasta 2 DOIs cada uno; OpenAlex acepta 50 valores por filtro)


@dataclass
class CitationInfo:
    openalex_ids: list[str] = field(default_factory=list)  # preprint y versión publicada pueden ser 2 registros
    references: list[str] = field(default_factory=list)    # ids OpenAlex de los trabajos que cita
    cited_by_count: int | None = None


def _base_id(paper_id: str) -> str:
    """Id de arXiv sin versión: "2312.13991v1" -> "2312.13991", "cs/0607085v2" -> "cs/0607085"."""
    return re.sub(r"v\d+$", "", paper_id)


def _query(filter_: str, api_key: str | None) -> list[dict]:
    params = {"filter": filter_, "select": FIELDS, "per_page": 200}
    if api_key:
        params["api_key"] = api_key
    resp = requests.get(API_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=60)
    resp.raise_for_status()
    time.sleep(0.2)
    return resp.json().get("results", [])


def _add_work(ci: CitationInfo, work: dict) -> None:
    if work["id"] in ci.openalex_ids:
        return
    ci.openalex_ids.append(work["id"])
    ci.references = sorted(set(ci.references) | set(work.get("referenced_works") or []))
    ci.cited_by_count = max(ci.cited_by_count or 0, work.get("cited_by_count") or 0)


def _cache_file(paper: Paper):
    return OPENALEX_DIR / f"{paper.id.replace('/', '_')}.json"


def fetch_citations(papers: list[Paper], api_key: str | None = None) -> dict[str, CitationInfo]:
    """Info de citas por id de paper. Rellena `paper.openalex_id` y `paper.cited_by_count`.

    Busca por id de arXiv (`ids.arxiv`), no por el DOI de arXiv: OpenAlex fusiona
    el preprint con la versión publicada y el registro fusionado lleva el DOI de
    la revista, así que el filtro por DOI de arXiv no lo encuentra. Los que sigan
    sin aparecer se buscan por el DOI de revista que dio arXiv, si lo hay.
    Se guarda en cache/openalex/; un paper que OpenAlex no conoce queda con listas vacías.
    `api_key` es opcional: sin clave, OpenAlex reparte un presupuesto diario
    pequeño entre todos los usuarios de la misma IP (cada ejecución usa 2-3 peticiones).
    """
    api_key = api_key or os.environ.get("OPENALEX_API_KEY")
    info: dict[str, CitationInfo] = {}
    missing = []
    for p in papers:
        f = _cache_file(p)
        if f.exists():
            info[p.id] = CitationInfo(**json.loads(f.read_text(encoding="utf-8")))
        else:
            missing.append(p)

    for start in range(0, len(missing), BATCH):
        batch = missing[start : start + BATCH]
        found: dict[str, CitationInfo] = {p.id: CitationInfo() for p in batch}

        by_arxiv = {_base_id(p.id): p for p in batch}
        for work in _query("ids.arxiv:" + "|".join(by_arxiv), api_key):
            arxiv_url = (work.get("ids") or {}).get("arxiv") or ""
            paper = by_arxiv.get(arxiv_url.removeprefix("https://arxiv.org/abs/"))
            if paper is not None:
                _add_work(found[paper.id], work)

        by_doi = {p.doi.lower(): p for p in batch if p.doi and not found[p.id].openalex_ids}
        if by_doi:
            for work in _query("doi:" + "|".join(by_doi), api_key):
                paper = by_doi.get((work.get("doi") or "").lower().removeprefix("https://doi.org/"))
                if paper is not None:
                    _add_work(found[paper.id], work)

        OPENALEX_DIR.mkdir(parents=True, exist_ok=True)
        for p in batch:
            _cache_file(p).write_text(json.dumps(found[p.id].__dict__), encoding="utf-8")
            info[p.id] = found[p.id]

    for p in papers:
        ci = info[p.id]
        p.openalex_id = ci.openalex_ids[0] if ci.openalex_ids else None
        p.cited_by_count = ci.cited_by_count
    return info


def citation_matrices(papers: list[Paper], info: dict[str, CitationInfo]):
    """Devuelve (cites, coupling, has_refs).

    cites[i][j] = True si el paper i cita al j (dentro del conjunto analizado).
    coupling[i][j] = número de referencias que comparten i y j.
    has_refs[i] = OpenAlex tiene la lista de referencias del paper i.
    """
    n = len(papers)
    refs = [set(info[p.id].references) for p in papers]
    own = [set(info[p.id].openalex_ids) for p in papers]
    cites = [[bool(refs[i] & own[j]) for j in range(n)] for i in range(n)]
    coupling = [[len(refs[i] & refs[j]) if i != j else 0 for j in range(n)] for i in range(n)]
    has_refs = [bool(r) for r in refs]
    return cites, coupling, has_refs


def add_citation_relations(
    papers: list[Paper],
    relations: list[Relation],
    sims,
    concepts: dict[str, set[str]],
    cites: list[list[bool]],
    coupling: list[list[int]],
) -> list[Relation]:
    """Anota cada arista con citas y acoplamiento, y crea arista para toda cita directa.

    Una cita es la relación más fuerte que hay, así que siempre se dibuja aunque
    los abstracts no se parezcan. El acoplamiento solo anota (crearía demasiadas
    aristas: compartir un clásico del campo no hace a dos papers cercanos).
    """
    index = {p.id: k for k, p in enumerate(papers)}
    by_pair = {frozenset((r.source, r.target)): r for r in relations}
    result = list(relations)
    for r in relations:
        i, j = index[r.source], index[r.target]
        r.coupling = coupling[i][j]
        r.citing = [papers[k].id for k, other in ((i, j), (j, i)) if cites[k][other]]

    for i in range(len(papers)):
        for j in range(i + 1, len(papers)):
            if not (cites[i][j] or cites[j][i]):
                continue
            a, b = papers[i], papers[j]
            if frozenset((a.id, b.id)) in by_pair:
                continue
            result.append(Relation(
                source=a.id,
                target=b.id,
                similarity=float(sims[i, j]),
                shared_keywords=sorted(concepts[a.id] & concepts[b.id]),
                shared_categories=sorted(set(a.categories) & set(b.categories)),
                shared_authors=[],
                citing=[papers[k].id for k, other in ((i, j), (j, i)) if cites[k][other]],
                coupling=coupling[i][j],
            ))
    return result
