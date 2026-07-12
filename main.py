"""
Main entry point: runs the full CUAD document-processing pipeline.

    1. Load a sample of 50 contracts from CUAD.
    2. Extract text from each PDF.
    3. Normalize the text.
    4. Extract termination / confidentiality / liability clauses (LLM).
    5. Generate a 100-150 word summary (LLM).
    6. Write results to CSV and JSON.

Usage:
    export CUAD_ROOT=/path/to/CUAD_v1
    python main.py
"""

import json
import logging
import os

import pandas as pd
from tqdm import tqdm

from config import OUTPUT_CSV, OUTPUT_JSON, OUTPUT_DIR, NUM_CONTRACTS
from data_loader import load_contract_sample
from pdf_extractor import extract_text
from preprocess import normalize_text
from clause_extractor import extract_all_clauses
from summarizer import summarize_contract

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def process_contract(record: dict) -> dict:
    contract_id = record["contract_id"]
    raw_text = extract_text(record["pdf_path"])
    text = normalize_text(raw_text)

    if not text.strip():
        logger.warning(f"{contract_id}: no extractable text, skipping LLM calls.")
        return {
            "contract_id": contract_id,
            "summary": "",
            "termination_clause": "",
            "confidentiality_clause": "",
            "liability_clause": "",
            "error": "no_extractable_text",
        }

    clauses = extract_all_clauses(text)
    summary = summarize_contract(text)

    return {
        "contract_id": contract_id,
        "summary": summary,
        "termination_clause": clauses["termination_clause"]["clause_text"],
        "termination_explanation": clauses["termination_clause"]["explanation"],
        "confidentiality_clause": clauses["confidentiality_clause"]["clause_text"],
        "confidentiality_explanation": clauses["confidentiality_clause"]["explanation"],
        "liability_clause": clauses["liability_clause"]["clause_text"],
        "liability_explanation": clauses["liability_clause"]["explanation"],
        "error": "",
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info(f"Sampling {NUM_CONTRACTS} contracts from CUAD...")
    contracts = load_contract_sample()
    logger.info(f"Loaded {len(contracts)} contracts.")

    results = []
    for record in tqdm(contracts, desc="Processing contracts"):
        try:
            result = process_contract(record)
        except Exception as e:
            logger.error(f"Failed on {record['contract_id']}: {e}")
            result = {
                "contract_id": record["contract_id"],
                "summary": "",
                "termination_clause": "",
                "confidentiality_clause": "",
                "liability_clause": "",
                "error": str(e),
            }
        results.append(result)

    # Write JSON (full detail, including explanations)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

    # Write CSV (matches the deliverable spec exactly)
    df = pd.DataFrame(results)[[
        "contract_id", "summary", "termination_clause",
        "confidentiality_clause", "liability_clause",
    ]]
    df.to_csv(OUTPUT_CSV, index=False)

    logger.info(f"Done. Wrote {OUTPUT_CSV} and {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
