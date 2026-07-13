"""Samples a reproducible subset of CUAD contracts (PDF file paths) to run the pipeline on."""

import glob
import os
import random
from typing import List, Dict

import pandas as pd

from config import PDF_DIR, MASTER_CLAUSES_CSV, NUM_CONTRACTS, RANDOM_SEED


def _list_all_pdfs() -> List[str]:
    pattern = os.path.join(PDF_DIR, "**", "*.pdf")
    return sorted(glob.glob(pattern, recursive=True))


def load_contract_sample(n: int = NUM_CONTRACTS, seed: int = RANDOM_SEED) -> List[Dict]:
    all_pdfs = _list_all_pdfs()
    if not all_pdfs:
        raise FileNotFoundError(
            f"No PDFs found under {PDF_DIR}. Check config.CUAD_ROOT points at "
            "your unzipped CUAD_v1 folder (the one with full_contract_pdf/)."
        )

    random.seed(seed)
    sample = random.sample(all_pdfs, min(n, len(all_pdfs)))

    ground_truth = {}
    if os.path.exists(MASTER_CLAUSES_CSV):
        df = pd.read_csv(MASTER_CLAUSES_CSV)
        df["_key"] = df["Filename"].astype(str).str.replace(".pdf", "", regex=False)
        ground_truth = df.set_index("_key").to_dict(orient="index")

    contracts = []
    for pdf_path in sample:
        contract_id = os.path.splitext(os.path.basename(pdf_path))[0]
        record = {
            "contract_id": contract_id,
            "pdf_path": pdf_path,
            "ground_truth": ground_truth.get(contract_id, {}),
        }
        contracts.append(record)

    return contracts