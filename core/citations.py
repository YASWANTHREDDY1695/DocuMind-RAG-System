"""Checks each citation in an answer against the text that was actually retrieved.

The model is asked to cite a file and page, but asking is not proof. This module
needs no LLM call: it looks up the cited page among the retrieved passages and
measures how much of the claim appears there.
"""
import re
from typing import Dict, List

CITATION = re.compile(r"\[Source:\s*(?P<file>[^\]]+?),\s*Pages?:\s*(?P<pages>\d+(?:\s*(?:,|and|-)\s*\d+)*)\]", re.I)

SUPPORTED = "supported"  # the cited page was retrieved and backs the claim
WEAK = "weak"            # the cited page was retrieved, but the overlap is low or a number is missing
MISSING = "missing"      # the cited page was never retrieved

MIN_OVERLAP = 0.5
_STOPWORDS = set(
    "about above according also and are because been between both but can could did does each for from had has have "
    "how into its more most not only other over same should such than that the their them then there these they this "
    "those through under used uses using very was were what when where which while who will with would document page".split()
)


def _stem(word: str) -> str:
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)]
    return word


def _numbers(text: str) -> set:
    return {n.replace(",", "") for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}


def _words(text: str) -> set:
    # Join words that the PDF split across lines ("posi-\ntion")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text.lower())
    return {_stem(w) for w in re.findall(r"[^\W\d_]{3,}", text) if w not in _STOPWORDS}


def _claim_before(answer: str, start: int, previous_end: int) -> str:
    """The sentence that a citation is attached to."""
    text = answer[previous_end:start].strip()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if re.search(r"\w", s)]
    return sentences[-1].strip(" -*•") if sentences else ""


def check_citations(answer: str, documents: List) -> List[Dict]:
    """Returns one result per cited page, in the order they appear in the answer."""
    passages: Dict[tuple, str] = {}
    for doc in documents:
        key = (str(doc.metadata.get("source", "")).strip().lower(), int(doc.metadata.get("page", 0)) + 1)
        passages[key] = passages.get(key, "") + "\n" + doc.page_content

    results, previous_end, claim = [], 0, ""
    for match in CITATION.finditer(answer):
        # Back-to-back citations share the same claim
        claim = _claim_before(answer, match.start(), previous_end) or claim
        previous_end = match.end()
        filename = match["file"].strip()
        for page in map(int, re.findall(r"\d+", match["pages"])):
            passage = passages.get((filename.lower(), page))
            overlap = 0.0
            if passage is None:
                status = MISSING
            else:
                wanted = _words(claim)
                overlap = len(wanted & _words(passage)) / len(wanted) if wanted else 0.0
                numbers_found = _numbers(claim) <= _numbers(passage)
                status = SUPPORTED if overlap >= MIN_OVERLAP and numbers_found else WEAK
            results.append({"filename": filename, "page": page, "claim": claim, "status": status, "overlap": round(overlap, 2)})
    return results
