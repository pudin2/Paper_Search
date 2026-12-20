"""Evaluación de la similitud semántica contra las citas (verdad de referencia externa).

Un par de papers se considera "relacionado" si uno cita al otro o si comparten
al menos `min_coupling` referencias (acoplamiento bibliográfico). Esa señal no
usa los embeddings, así que permite medir qué tan bien la similitud de abstracts
detecta relaciones reales y elegir umbrales con un criterio en vez de a mano.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .fetcher import Paper
from .relations import Relation


def _auc_with_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """AUC y su intervalo bootstrap al 95 % (remuestreando pares)."""
    auc = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            boots.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(auc), float(lo), float(hi)


def evaluate(
    papers: list[Paper],
    sims: np.ndarray,
    relations: list[Relation],
    cites: list[list[bool]],
    coupling: list[list[int]],
    has_refs: list[bool],
    levels: tuple[int, ...] = (1, 2),
) -> dict:
    """Métricas por nivel de acoplamiento mínimo. Solo cuentan pares cuyos dos
    papers tienen lista de referencias en OpenAlex.

    - auc: probabilidad de que un par relacionado tenga más similitud de abstract
      que uno no relacionado (0.5 = azar, 1 = perfecto), con IC 95 % bootstrap.
    - spearman_coupling: correlación de rango entre similitud y nº de referencias compartidas.
    - edges: precisión de las aristas del grafo (fracción de relacionadas) y su
      "lift" sobre la tasa base; por separado las de similitud y las de texto completo.
    - sweep: precisión, exhaustividad y F1 de un umbral fijo θ sobre la similitud.
    """
    n = len(papers)
    index = {p.id: k for k, p in enumerate(papers)}
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if has_refs[i] and has_refs[j]]
    result = {"evaluable_pairs": len(pairs), "papers_with_references": int(sum(has_refs)), "levels": {}}
    if len(pairs) < 10:
        return result

    s = np.array([sims[i, j] for i, j in pairs])
    k = np.array([coupling[i][j] for i, j in pairs])
    cited = np.array([cites[i][j] or cites[j][i] for i, j in pairs])
    rho = spearmanr(s, k).statistic
    result["spearman_coupling"] = None if np.isnan(rho) else round(float(rho), 3)

    for level in levels:
        y = (cited | (k >= level)).astype(int)
        entry = {"positives": int(y.sum()), "base_rate": round(float(y.mean()), 4)}
        if 0 < y.sum() < len(y):
            auc, lo, hi = _auc_with_ci(y, s)
            entry["auc"] = round(auc, 3)
            entry["auc_ci95"] = [round(lo, 3), round(hi, 3)]

        positive = {pair for pair, label in zip(pairs, y) if label}
        evaluable = set(pairs)
        for kind, chosen in (
            ("similarity_edges", [r for r in relations if not r.via_fulltext and not r.citing]),
            ("fulltext_edges", [r for r in relations if r.via_fulltext]),
        ):
            keys = [tuple(sorted((index[r.source], index[r.target]))) for r in chosen]
            keys = [key for key in keys if key in evaluable]
            if keys:
                precision = sum(key in positive for key in keys) / len(keys)
                entry[kind] = {
                    "evaluated": len(keys),
                    "precision": round(precision, 3),
                    "lift": round(precision / y.mean(), 2) if y.mean() else None,
                }

        sweep = []
        for theta in np.arange(0.20, 0.71, 0.05):
            pred = s >= theta
            tp = int((pred & (y == 1)).sum())
            prec = tp / pred.sum() if pred.sum() else 0.0
            rec = tp / y.sum() if y.sum() else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            sweep.append({"theta": round(float(theta), 2), "edges": int(pred.sum()),
                          "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)})
        entry["sweep"] = sweep
        entry["best_theta_f1"] = max(sweep, key=lambda r: r["f1"])["theta"]
        result["levels"][str(level)] = entry
    return result


def summary_lines(ev: dict) -> list[str]:
    """Resumen legible para la consola."""
    lines = [f"  {ev['evaluable_pairs']} pares evaluables ({ev['papers_with_references']} papers con referencias)"]
    if "spearman_coupling" in ev:
        lines.append(f"  correlación (Spearman) similitud ~ referencias compartidas: {ev['spearman_coupling']}")
    for level, e in ev["levels"].items():
        head = f"  relacionado = cita o ≥{level} referencias comunes: {e['positives']} pares (tasa base {e['base_rate']:.1%})"
        lines.append(head)
        if "auc" in e:
            lines.append(f"    AUC de la similitud: {e['auc']} (IC95 {e['auc_ci95'][0]}–{e['auc_ci95'][1]})")
        for kind, name in (("similarity_edges", "aristas por similitud"), ("fulltext_edges", "aristas por texto completo")):
            if kind in e:
                x = e[kind]
                lines.append(f"    {name}: precisión {x['precision']:.1%} sobre {x['evaluated']} (×{x['lift']} sobre el azar)")
        lines.append(f"    θ con mejor F1: {e['best_theta_f1']}")
    return lines
