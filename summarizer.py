"""
Part B: Contract summarization.

Uses a map-reduce approach for long contracts: each chunk is summarized
individually ("map"), then the chunk summaries are combined into a single
100-150 word summary ("reduce"). Short contracts skip straight to a single
summarization call.
"""

from llm_client import call_llm
from preprocess import chunk_text

MAX_SUMMARY_CHUNKS = 6


def _select_chunks(chunks, max_chunks=MAX_SUMMARY_CHUNKS):
    if len(chunks) <= max_chunks:
        return chunks
    step = len(chunks) / max_chunks
    indices = sorted({int(i * step) for i in range(max_chunks)})
    return [chunks[i] for i in indices]

MAP_SYSTEM_PROMPT = """You are summarizing part of a legal contract. In 2-3 \
sentences, note any information relevant to: the purpose of the agreement, \
obligations of either party, and any risks, penalties, or liability terms \
mentioned in this excerpt. If this excerpt is boilerplate with nothing \
relevant, say "No material terms in this section." Do not use markdown."""

REDUCE_SYSTEM_PROMPT = """You are a contract-review assistant. You will be \
given partial notes extracted from different sections of the same contract. \
Write a single, coherent summary of the ENTIRE contract in 100-150 words \
that covers:
1. The purpose of the agreement.
2. Key obligations of each party.
3. Notable risks or penalties.
Write in plain prose (no headers, no bullet points, no markdown). \
Do not mention that you were given "notes" or "excerpts" — write as if \
summarizing the contract directly."""

DIRECT_SYSTEM_PROMPT = """You are a contract-review assistant. Summarize \
the following contract in 100-150 words, covering:
1. The purpose of the agreement.
2. Key obligations of each party.
3. Notable risks or penalties.
Write in plain prose (no headers, no bullet points, no markdown)."""


def summarize_contract(contract_text: str) -> str:
    chunks = chunk_text(contract_text)

    if len(chunks) == 1:
        return call_llm(DIRECT_SYSTEM_PROMPT, chunks[0]).strip()
    chunks = _select_chunks(chunks)
    # Map: summarize each chunk
    partial_notes = []
    for chunk in chunks:
        note = call_llm(MAP_SYSTEM_PROMPT, chunk).strip()
        if "no material terms" not in note.lower():
            partial_notes.append(note)

    # Reduce: combine into final summary
    combined_notes = "\n".join(f"- {n}" for n in partial_notes)
    final_summary = call_llm(REDUCE_SYSTEM_PROMPT, combined_notes).strip()
    return final_summary
