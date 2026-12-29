"""Read the two lists that the paper prints, at run time, from a plain-text copy of the paper (arXiv 2312.09843 v2).

Table A2: the terms that flag an AI paper (term, then its count line).
Table A3: the regular expressions that turn an answer about high-performance computing into Yes or No.
Nothing of these lists is typed into our code. To make the text from the arXiv PDF: python3 code/paper_text.py <pdf> <txt>.
"""
import re

QUOTES = "\u2018\u2019'`"


def _block(text, start, stop):
    i = text.find(start)
    if i < 0:
        raise SystemExit(f"paper text: '{start}' not found; is this the arXiv version 2 text?")
    j = text.find(stop, i + len(start))
    return text[i:j if j > 0 else None]


def ai_terms(text):
    """Terms of Table A2, lower case, in the printed order."""
    block = _block(text, "Table A2", "Table A3")
    terms = []
    for line in block.splitlines()[1:]:
        s = line.strip()
        if not s or s.startswith("===") or s in ("Term", "Count [%]"):
            continue
        # count lines look like "719,132 [44.93]"; page numbers are bare digits
        m = re.match(r"^(.*?)\s*([\d,]+\s*\[[\d.]+\])?$", s)
        name = (m.group(1) or "").strip()
        if not name or re.fullmatch(r"[\d,\s\[\].]+", name) or name.startswith("Term"):
            continue
        terms.append(name.lower())
    return terms


def hpc_patterns(text):
    """(label, pattern) pairs of Table A3. The paper's caret sign is read as the start anchor."""
    block = _block(text, "Table A3", "Notes:")
    out, label = [], None
    for line in block.splitlines()[1:]:
        s = line.strip()
        m = re.match(r"^(Label\s+Regular Expression\s*)?(Yes|No)?\s*(.*)$", s)
        if m.group(2):
            label = m.group(2)
        rest = m.group(3).strip()
        if label and rest and rest[0] in QUOTES:
            pat = rest.strip(QUOTES).replace("\u02c6", "^")
            out.append((label, pat))
    return out
