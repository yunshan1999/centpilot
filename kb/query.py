"""
Two-stage retrieval from the centrality knowledge base.

Stage 1: Query document-level summaries → find best PDF(s)
Stage 2: Query page-level chunks within best PDF → top-k pages

Usage (programmatic):
    from kb.query import query_kb, auto_query_for_step
    results = query_kb("pileup rejection at 7.7 GeV", energy="7p7")
"""

from __future__ import annotations

from pathlib import Path


# ---------------------------------------------------------------------------
# Query classification
# ---------------------------------------------------------------------------

_SINGLE_HOP_KEYWORDS = [
    "npp", "k value", "x value", "eff", "chi2", "npart", "ncoll",
    "refmult cut", "centrality cut", "sigma", "cross section",
    "fit range", "parameter",
]

_MULTI_HOP_KEYWORDS = [
    "how", "method", "approach", "procedure", "strategy",
    "why", "compare", "difference", "systematic",
]


def classify_query(query: str) -> str:
    """Classify query as single_hop (specific value) or multi_hop (methodological)."""
    q_lower = query.lower()
    single_score = sum(1 for kw in _SINGLE_HOP_KEYWORDS if kw in q_lower)
    multi_score = sum(1 for kw in _MULTI_HOP_KEYWORDS if kw in q_lower)
    return "single_hop" if single_score > multi_score else "multi_hop"


# ---------------------------------------------------------------------------
# Core query
# ---------------------------------------------------------------------------

def query_kb(query: str,
             energy: str | None = None,
             include_general: bool = False,
             include_other_energies: bool = False,
             top_k: int = 2,
             max_distance: float = 0.55,
             store_dir: str | Path = "kb/store") -> list[dict]:
    """Two-stage retrieval from ChromaDB.

    Args:
        query: Search query string
        energy: Current energy label (e.g. '7p7'). Filters results by default.
        include_general: Include general-study PDFs (no energy tag)
        include_other_energies: Include results from other energies
        top_k: Number of page-level results to return
        max_distance: Maximum cosine distance threshold. Results above this
            are considered weak matches and filtered out. Set to None to disable.
        store_dir: ChromaDB persistent directory

    Returns:
        List of result dicts with keys: text, pdf, page, energy, step,
        image_path, source, score, granularity
    """
    import chromadb

    store_path = Path(store_dir)
    if not store_path.exists():
        return []

    client = chromadb.PersistentClient(path=str(store_path))
    try:
        collection = client.get_collection("centrality_kb")
    except Exception:
        return []

    # Build where filter for energy scoping
    where_filter = _build_energy_filter(energy, include_general, include_other_energies)

    # Stage 1: find best document(s)
    doc_where = {"granularity": "document"}
    if where_filter:
        doc_where = {"$and": [doc_where, where_filter]}

    try:
        doc_results = collection.query(
            query_texts=[query],
            n_results=3,
            where=doc_where,
        )
    except Exception:
        # Fallback: query without energy filter
        doc_results = collection.query(
            query_texts=[query],
            n_results=3,
            where={"granularity": "document"},
        )

    if not doc_results["ids"][0]:
        # No document-level results; try direct page query
        return _query_pages_direct(collection, query, where_filter, top_k)

    # Get best PDF stem(s)
    best_stems = []
    for meta in doc_results["metadatas"][0]:
        stem = meta.get("pdf_stem", "")
        if stem and stem not in best_stems:
            best_stems.append(stem)
    best_stems = best_stems[:2]  # Top 2 PDFs

    # Stage 2: query pages within best PDF(s)
    page_where = {
        "$and": [
            {"granularity": "page"},
            {"pdf_stem": {"$in": best_stems}} if len(best_stems) > 1
            else {"pdf_stem": best_stems[0]},
        ]
    }

    page_results = collection.query(
        query_texts=[query],
        n_results=top_k,
        where=page_where,
    )

    # Also include user-saved results for current energy
    user_results = _query_user_saved(collection, query, energy, top_k=2)

    # Merge and format
    results = _format_results(page_results) + user_results
    # Rerank: boost content-rich pages (figures, tables, text length).
    # A slide with plots/tables and substantial text is more useful than
    # a title or conclusion slide that happens to match keywords.
    for r in results:
        text_len = len(r.get("text", ""))
        n_images = r.get("n_images", 0)
        n_tables = r.get("n_tables", 0)

        # Content richness adjustment (negative = boost, positive = penalize)
        adj = 0.0
        # Text length: penalize very short, boost long
        if text_len < 100:
            adj += 0.10
        elif text_len > 500:
            adj -= 0.02
        # Figures: each figure is a strong signal of real content
        adj -= min(n_images, 5) * 0.02
        # Tables: data tables are highly informative
        adj -= min(n_tables, 3) * 0.03

        r["score"] = r.get("score", 0) + adj
    # Sort by score (distance — lower is better)
    results.sort(key=lambda r: r.get("score", 999))
    # Filter out weak matches
    if max_distance is not None:
        results = [r for r in results if r.get("score", 999) <= max_distance]
    return results[:top_k]


def _build_energy_filter(energy, include_general, include_other_energies):
    """Build ChromaDB where filter for energy scoping."""
    if not energy or include_other_energies:
        return None

    conditions = [{"energy": energy}]
    if include_general:
        conditions.append({"energy": ""})

    # Always include user-saved for current energy
    conditions.append({"source": "user"})

    if len(conditions) == 1:
        return conditions[0]
    return {"$or": conditions}


def _query_pages_direct(collection, query, where_filter, top_k):
    """Direct page query when no document-level results exist."""
    page_where = {"granularity": "page"}
    if where_filter:
        page_where = {"$and": [page_where, where_filter]}

    try:
        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where=page_where,
        )
    except Exception:
        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where={"granularity": "page"},
        )

    return _format_results(results)


def _query_user_saved(collection, query, energy, top_k=2):
    """Query user-saved entries for current energy."""
    where = {"$and": [{"source": "user"}, {"energy": energy or ""}]}
    try:
        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where,
        )
        return _format_results(results)
    except Exception:
        return []


def _format_results(raw_results) -> list[dict]:
    """Convert ChromaDB query results to standard format."""
    results = []
    if not raw_results or not raw_results["ids"][0]:
        return results

    ids = raw_results["ids"][0]
    documents = raw_results["documents"][0]
    metadatas = raw_results["metadatas"][0]
    distances = raw_results["distances"][0] if raw_results.get("distances") else [0] * len(ids)

    for i, (doc_id, text, meta, dist) in enumerate(zip(ids, documents, metadatas, distances)):
        results.append({
            "id": doc_id,
            "text": text,
            "pdf": meta.get("pdf", ""),
            "page": meta.get("page", 0),
            "energy": meta.get("energy", ""),
            "step": meta.get("step", ""),
            "image_path": meta.get("image_path", ""),
            "source": meta.get("source", "slide"),
            "granularity": meta.get("granularity", "page"),
            "score": round(dist, 4),
            "n_images": meta.get("n_images", 0),
            "n_tables": meta.get("n_tables", 0),
        })

    return results


# ---------------------------------------------------------------------------
# Auto-query per step
# ---------------------------------------------------------------------------

_STEP_QUERIES = {
    "step1": "pileup rejection RefMult vs TOFMatch cut polynomial NBD",
    "step2": "luminosity correction BBC ZDC rate dependence",
    "step3": "Vz correction vertex dependence h ratio erf fit",
    "step4": "Glauber model fitting npp k x eff chi2 MCMC grid search",
    "step5": "centrality definition bins RefMult cuts Npart Ncoll trigger efficiency",
}


def auto_query_for_step(step: str, energy: str | None = None,
                        store_dir: str | Path = "kb/store") -> list[dict]:
    """Run a pre-built query for a given analysis step.

    Returns top-2 results scoped to current energy by default.
    """
    query = _STEP_QUERIES.get(step)
    if not query:
        return []

    # Add energy to query for better matching
    if energy:
        energy_gev = energy.replace("p", ".")
        query = f"{energy_gev} GeV {query}"

    return query_kb(query, energy=energy, top_k=2, store_dir=store_dir)


# ---------------------------------------------------------------------------
# Display formatting
# ---------------------------------------------------------------------------

def format_results_for_display(results: list[dict]) -> list[dict]:
    """Format results for frontend display (truncate text, add labels)."""
    formatted = []
    for r in results:
        text_preview = r["text"][:300] + "..." if len(r["text"]) > 300 else r["text"]
        source_label = r["pdf"] if r["source"] == "slide" else "User note"
        if r["page"]:
            source_label += f" (p{r['page']})"

        formatted.append({
            "source_label": source_label,
            "text_preview": text_preview,
            "full_text": r["text"],
            "image_path": r.get("image_path", ""),
            "energy": r.get("energy", ""),
            "step": r.get("step", ""),
            "score": r.get("score", 0),
            "source": r.get("source", "slide"),
        })
    return formatted
