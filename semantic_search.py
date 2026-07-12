"""
Bonus feature: semantic search over the extracted clauses.

Builds sentence embeddings for every extracted clause across the 50-contract
corpus and lets you query in natural language, e.g.
    "Which contracts let either party terminate for convenience?"
to retrieve the most similar clauses ranked by cosine similarity.

Usage (after running main.py to produce outputs/contract_extractions.json):
    python semantic_search.py "termination for convenience"
"""

import json
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, OUTPUT_JSON

_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def build_clause_index(results_path: str = OUTPUT_JSON):
    """Flatten every (contract, clause_type) extraction into a searchable
    list of {contract_id, clause_type, clause_text} plus its embedding."""
    with open(results_path) as f:
        results = json.load(f)

    entries = []
    for r in results:
        for clause_type in ("termination_clause", "confidentiality_clause", "liability_clause"):
            text = r.get(clause_type, "")
            if text and text != "NOT_FOUND":
                entries.append({
                    "contract_id": r["contract_id"],
                    "clause_type": clause_type,
                    "clause_text": text,
                })

    model = _get_model()
    embeddings = model.encode([e["clause_text"] for e in entries], normalize_embeddings=True)
    return entries, np.array(embeddings)


def search(query: str, entries, embeddings, top_k: int = 5):
    model = _get_model()
    query_vec = model.encode([query], normalize_embeddings=True)[0]
    scores = embeddings @ query_vec  # cosine similarity (vectors are normalized)
    top_idx = np.argsort(-scores)[:top_k]
    return [(entries[i], float(scores[i])) for i in top_idx]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python semantic_search.py "your query"')
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    entries, embeddings = build_clause_index()
    results = search(query, entries, embeddings)

    print(f"\nTop matches for: \"{query}\"\n")
    for entry, score in results:
        print(f"[{score:.3f}] {entry['contract_id']} — {entry['clause_type']}")
        print(f"    {entry['clause_text'][:200]}...\n")
