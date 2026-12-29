"""Make a plain-text copy of the paper's PDF (arXiv 2312.09843 version 2), page by page, for code/paper_lists.py.

  python3 code/paper_text.py <paper.pdf> <paper.txt>
Needs PyMuPDF (pip install pymupdf).
"""
import sys

import fitz  # PyMuPDF


def main(pdf, txt):
    doc = fitz.open(pdf)
    with open(txt, "w", encoding="utf-8") as f:
        for i, page in enumerate(doc):
            f.write(f"=== PAGE {i + 1} ===\n{page.get_text()}\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
