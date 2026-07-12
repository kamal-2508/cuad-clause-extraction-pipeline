# CUAD Contract Clause Extraction & Summarization Pipeline

An LLM-powered pipeline that extracts **termination**, **confidentiality**,
and **liability** clauses from legal contracts and generates a concise
summary of each, using the [CUAD](https://www.atticusprojectai.org/cuad)
dataset as the source corpus.

## Approach

1. **Sampling** — 50 contracts are randomly sampled (fixed seed, so the run
   is reproducible) from CUAD's `full_contract_pdf/` directory.
2. **PDF extraction** — text is pulled from each PDF with `pdfplumber`
   (falls back to `PyPDF2` if a file fails to parse).
3. **Normalization** — de-hyphenates line-wrapped words, collapses stray
   line breaks from PDF layout, strips page-number footers.
4. **Chunking + keyword pre-filtering** — long contracts are split into
   overlapping ~3,000-character chunks. For clause extraction, chunks are
   ranked by keyword overlap (e.g. "terminat", "confidential", "indemnif")
   and only the top 2-3 relevant chunks are sent to the LLM per clause type —
   this keeps prompts small and avoids blowing the context window on long
   documents, rather than sending the entire contract on every call.
5. **Clause extraction (Part A)** — a local LLM (via [Ollama](https://ollama.com))
   is prompted with a role instruction + **few-shot examples** to extract
   each clause verbatim as JSON, or return `NOT_FOUND` if absent.
6. **Summarization (Part B)** — short contracts are summarized directly;
   long contracts use a **map-reduce** approach (each chunk summarized
   individually, then combined into one 100-150 word summary) so nothing
   past the context window gets silently dropped.
7. **Output** — results are written to both CSV and JSON.

### Flow diagram

```mermaid
flowchart TD
    A[CUAD dataset: full_contract_pdf/] --> B[Sample 50 contracts]
    B --> C[Extract text: pdfplumber / PyPDF2]
    C --> D[Normalize text]
    D --> E[Chunk text]
    E --> F[Keyword-filter chunks per clause type]
    F --> G["LLM: extract termination clause"]
    F --> H["LLM: extract confidentiality clause"]
    F --> I["LLM: extract liability clause"]
    E --> J["LLM: map-reduce summarization"]
    G --> K[Aggregate results]
    H --> K
    I --> K
    J --> K
    K --> L[contract_extractions.csv]
    K --> M[contract_extractions.json]
    M -.optional.-> N["Bonus: semantic_search.py
    (embeddings over extracted clauses)"]
```

## Setup

```bash
# 1. Create environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Install & start Ollama, then pull a model
#    https://ollama.com/download
ollama pull llama3.1:8b
ollama serve   # usually runs automatically after install

# 3. Point the pipeline at your unzipped CUAD_v1 folder
#    (the one containing full_contract_pdf/, master_clauses.csv, CUAD_v1.json)
export CUAD_ROOT=/path/to/CUAD_v1
```

## Run

```bash
python main.py
```

Outputs are written to:
- `outputs/contract_extractions.csv` — `[contract_id, summary,
  termination_clause, confidentiality_clause, liability_clause]`
- `outputs/contract_extractions.json` — same data plus per-clause
  explanations and any per-contract errors.

## Bonus: semantic search

After `main.py` has produced `outputs/contract_extractions.json`, search
across every extracted clause by meaning rather than keyword:

```bash
python semantic_search.py "termination for convenience with short notice"
```

This embeds all extracted clauses with `sentence-transformers
(all-MiniLM-L6-v2)` and ranks them by cosine similarity to your query.

## Dataset verification

CUAD's official documentation and NeurIPS paper (Hendrycks et al., 2021) state the full
release contains 510 contracts. Two independent download methods (`git clone` and the
official `hf download` CLI) against the HuggingFace mirror
(`theatticusproject/cuad`) both consistently yielded **199 verified, valid PDF files**
(confirmed non-corrupted: correct byte sizes, real extractable text, matching CUAD's
official category/naming conventions) rather than the full 510. This appears to be an
incomplete upload on that particular mirror, not a download error — file sizes and
counts were reproducible across both tools. Since the assignment only requires a
50-contract subset, this pipeline draws its random sample from the 199 verified
contracts available, which is more than sufficient and does not affect result validity.

## Note on `NOT_FOUND` results

Across two independent 50-contract runs (different random samples), a consistent
portion of contracts returned `NOT_FOUND` for one or more clause types — most often
confidentiality clauses (~35-36% of contracts). To rule out a pipeline bug, this was
investigated directly against CUAD's raw contract text: for contracts where a
confidentiality clause was not found, the literal word "confidential" was searched for
in the source text. In every case checked, "confidential" did not appear at all. Many
CUAD entries are partial SEC exhibit filings (e.g. a single pricing schedule or
amendment page) rather than complete standalone contracts, and simply do not contain
every clause type. The `NOT_FOUND` rate therefore reflects genuine clause absence in
the source documents rather than an extraction failure.

## Design notes / trade-offs

- **Local model choice**: the pipeline defaults to `llama3.1:8b` via Ollama
  so it runs fully offline with no API costs — swap `OLLAMA_MODEL` in
  `config.py` for a larger/smaller model to trade off speed vs. accuracy.
- **Keyword pre-filtering before the LLM call** trades a small amount of
  recall (a clause using unusual wording with none of the keywords could be
  missed) for much lower latency/cost on long contracts. This could be
  swapped for the embeddings module (`semantic_search.py`) to retrieve
  relevant chunks by meaning instead of exact keyword match.
- **Deterministic extraction**: `temperature=0` for reproducible clause
  extraction across runs.
- **Errors are captured, not fatal**: a single unparseable PDF or LLM
  failure is logged and recorded per-contract rather than crashing the
  whole batch run.

## Project structure

```
cuad_pipeline/
├── config.py              # paths, model settings, chunking params
├── data_loader.py          # samples 50 contracts, loads ground truth
├── pdf_extractor.py        # PDF -> raw text
├── preprocess.py            # normalization + chunking
├── llm_client.py            # Ollama wrapper (JSON-safe parsing, retries)
├── clause_extractor.py      # Part A: clause extraction + few-shot prompts
├── summarizer.py             # Part B: map-reduce summarization
├── semantic_search.py        # Bonus: embeddings-based clause search
├── main.py                   # pipeline entry point
├── requirements.txt
└── outputs/
    ├── contract_extractions.csv
    └── contract_extractions.json
```
