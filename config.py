"""
Central configuration for the CUAD clause-extraction pipeline.
Edit the paths below to point at your local copy of the CUAD dataset.
"""

import os

# --------------------------------------------------------------------------
# Paths — point these at your unzipped CUAD_v1 folder
# (the one containing full_contract_pdf/, master_clauses.csv, CUAD_v1.json)
# --------------------------------------------------------------------------
CUAD_ROOT = os.environ.get("CUAD_ROOT", "./CUAD_v1")

PDF_DIR = os.path.join(CUAD_ROOT, "full_contract_pdf")
MASTER_CLAUSES_CSV = os.path.join(CUAD_ROOT, "master_clauses.csv")
CUAD_JSON = os.path.join(CUAD_ROOT, "CUAD_v1.json")

OUTPUT_DIR = "./outputs"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "contract_extractions.csv")
OUTPUT_JSON = os.path.join(OUTPUT_DIR, "contract_extractions.json")

# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------
NUM_CONTRACTS = 50
RANDOM_SEED = 42

# --------------------------------------------------------------------------
# LLM (local, via Ollama — https://ollama.com)
# --------------------------------------------------------------------------
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLM_TEMPERATURE = 0.0  # deterministic extraction
LLM_MAX_RETRIES = 3

# --------------------------------------------------------------------------
# Text chunking (for long contracts that exceed context window)
# --------------------------------------------------------------------------
CHUNK_SIZE_CHARS = 3000
CHUNK_OVERLAP_CHARS = 300

# Keyword filters used to pre-select relevant chunks per clause type,
# which keeps prompts small and reduces LLM calls on long documents.
CLAUSE_KEYWORDS = {
    "termination_clause": [
        "terminat", "expir", "cancel", "end of this agreement", "notice of termination",
    ],
    "confidentiality_clause": [
        "confidential", "non-disclosure", "nondisclosure", "proprietary information",
    ],
    "liability_clause": [
        "liab", "indemnif", "damages", "limitation of liability", "hold harmless",
    ],
}

# --------------------------------------------------------------------------
# Embeddings (bonus: semantic search over extracted clauses)
# --------------------------------------------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
