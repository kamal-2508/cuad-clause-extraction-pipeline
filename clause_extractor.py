"""
Part A: LLM-powered clause extraction.

For each target clause type (termination, confidentiality, liability) we:
  1. Pre-filter the contract to the most relevant text chunks (keyword search),
     so we don't have to feed the whole contract to the LLM every time.
  2. Ask the LLM to return the clause verbatim (or "NOT_FOUND") plus a
     one-line plain-English explanation, as strict JSON.

Few-shot examples are included in the system prompt to stabilize the
output format and improve extraction accuracy (bonus requirement).
"""

from typing import Dict, List

from config import CLAUSE_KEYWORDS
from llm_client import call_llm_json
from preprocess import chunk_text, find_relevant_chunks

FEW_SHOT_EXAMPLES = """
Example 1
Contract excerpt: "This Agreement shall remain in effect for three (3) years \
from the Effective Date and may be terminated earlier by either party upon \
sixty (60) days written notice for any reason."
Output: {"clause_text": "This Agreement shall remain in effect for three (3) \
years from the Effective Date and may be terminated earlier by either party \
upon sixty (60) days written notice for any reason.", "explanation": \
"Either party may end the agreement early with 60 days' written notice."}

Example 2
Contract excerpt: "The parties acknowledge that Confidential Information \
disclosed hereunder shall not be used for any purpose other than evaluating \
the proposed transaction, and shall be protected with the same degree of \
care as the receiving party uses for its own confidential information."
Output: {"clause_text": "The parties acknowledge that Confidential \
Information disclosed hereunder shall not be used for any purpose other \
than evaluating the proposed transaction, and shall be protected with the \
same degree of care as the receiving party uses for its own confidential \
information.", "explanation": "Confidential information may only be used \
to evaluate the deal and must be protected with reasonable care."}

Example 3 (clause absent)
Contract excerpt: "This Agreement constitutes the entire understanding \
between the parties and supersedes all prior agreements."
Output: {"clause_text": "NOT_FOUND", "explanation": "No matching clause \
was found in the provided text."}
""".strip()

CLAUSE_PROMPTS = {
    "termination_clause": (
        "termination clause",
        "conditions under which the agreement can be terminated, notice "
        "periods, and any termination fees or triggers",
    ),
    "confidentiality_clause": (
        "confidentiality / non-disclosure clause",
        "obligations to keep information confidential, permitted "
        "disclosures, and duration of confidentiality obligations",
    ),
    "liability_clause": (
        "liability / indemnification clause",
        "limitations of liability, indemnification obligations, caps on "
        "damages, and exclusions of certain damage types",
    ),
}


def _build_system_prompt(clause_label: str, clause_focus: str) -> str:
    return f"""You are a contract-review assistant helping a lawyer find the \
{clause_label} in a commercial contract.

Focus on: {clause_focus}.

Rules:
- Only extract text that is actually present in the provided excerpt — never invent or paraphrase contract language.
- Return the clause as close to verbatim as possible (you may trim surrounding boilerplate).
- If no matching clause appears in the excerpt, return "NOT_FOUND" for clause_text.
- Respond with ONLY a single JSON object, no other text, in this exact format:
{{"clause_text": "...", "explanation": "..."}}

Here are examples of the expected input/output format:
{FEW_SHOT_EXAMPLES}"""


def extract_clause(contract_text: str, clause_key: str) -> Dict[str, str]:
    """Extract a single clause type from a contract."""
    clause_label, clause_focus = CLAUSE_PROMPTS[clause_key]
    keywords = CLAUSE_KEYWORDS[clause_key]

    chunks = chunk_text(contract_text)
    relevant = find_relevant_chunks(chunks, keywords, max_chunks=3)
    excerpt = "\n\n---\n\n".join(relevant)

    system_prompt = _build_system_prompt(clause_label, clause_focus)
    user_prompt = f"Contract excerpt(s):\n\n{excerpt}\n\nExtract the {clause_label}."

    result = call_llm_json(system_prompt, user_prompt)
    return {
        "clause_text": result.get("clause_text", "NOT_FOUND"),
        "explanation": result.get("explanation", ""),
    }


def extract_all_clauses(contract_text: str) -> Dict[str, Dict[str, str]]:
    """Run extraction for all three target clause types."""
    return {
        clause_key: extract_clause(contract_text, clause_key)
        for clause_key in CLAUSE_PROMPTS
    }
