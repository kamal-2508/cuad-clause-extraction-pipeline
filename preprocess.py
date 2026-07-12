"""
Text normalization and chunking utilities.
"""

import re
from typing import List

from config import CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS


def normalize_text(text: str) -> str:
    """Clean up raw PDF-extracted text: fix whitespace, de-hyphenate
    line-wrapped words, strip repeated page-header/footer noise."""
    if not text:
        return ""

    # Join words that were split across a line break with a hyphen
    text = re.sub(r"-\n(?=[a-z])", "", text)

    # Collapse newlines that are just mid-sentence wraps into spaces,
    # but keep real paragraph breaks (blank line) intact.
    text = re.sub(r"(?<![.\n:;])\n(?!\n)", " ", text)

    # Normalize whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip common page-number / footer artifacts like "Page 3 of 12"
    text = re.sub(r"Page \d+ of \d+", "", text, flags=re.IGNORECASE)

    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_CHARS,
                overlap: int = CHUNK_OVERLAP_CHARS) -> List[str]:
    """Split normalized text into overlapping chunks so long contracts
    fit within the LLM's context window."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def find_relevant_chunks(chunks: List[str], keywords: List[str], max_chunks: int = 3) -> List[str]:
    """Rank chunks by keyword hit count and return the top matches.
    Keeps clause-extraction prompts small on long contracts instead of
    sending the whole document to the LLM."""
    scored = []
    for chunk in chunks:
        lower = chunk.lower()
        score = sum(lower.count(kw.lower()) for kw in keywords)
        if score > 0:
            scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [c for _, c in scored[:max_chunks]]

    # Fallback: if no keyword hits anywhere, just use the first chunk
    # (better than returning nothing).
    return top if top else chunks[:1]
