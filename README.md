# Improvement of "Drivers and Barriers of AI Adoption and Use in Scientific Research" (Bianchini, Müller and Pelletier)

arXiv 2312.09843, version 2 of 22 February 2024 (journal version: Technological Forecasting and Social Change 220, 124303, 2025).

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, from publication records shaped like those of OpenAlex to the matched pairs and the conditional logit of Table 3, with
tests on made-up files. It was never run on the authors' data. Everything is in `improved/`. It holds none of the authors' materials, no text
of the paper and no input data.

## Where to get the original materials

- **The paper**: https://arxiv.org/abs/2312.09843v2. The authors published no code and no data for it; the journal page of the 2025 version says
  data are available on request. Section 2 of the report lists the places searched.
- **The text of the paper** (needed only for a run on real records): the code reads the AI terms of Table A2 and the expressions of Table A3
  from a plain-text copy of the arXiv PDF, made with `improved/code/paper_text.py`. The chain stops with a message when that file is missing.
  The tests use a made-up stand-in instead (`improved/test/standin_tables.txt`).
- **OpenAlex** (public, https://openalex.org): works, authorships with institution and country, and level-0 and level-1 concepts. The paper
  used the snapshot of August 2022.
- **Shanghai ranking** (public lists by year, https://www.shanghairanking.com).
- **Answers on high-performance computing**: the authors asked a paid question-answering service (Perplexity) about 12,500 cities. These answers
  are not public; the code reads them from a file and calls no service.

## Running

Python 3.11 with pandas, numpy and statsmodels (PyMuPDF to make the paper's text; gensim only for the Word2Vec mode). From `improved/`:

    python3 test/make_fake.py test/fake                                        # made-up records
    python3 code/run_all.py test/fake --paper-text test/standin_tables.txt     # the chain on them
    python3 test/run_tests.py test/fake                                        # 33 checks
    python3 test/planted.py test/fake                                          # 14 planted errors, about two minutes

With real records: `python3 code/paper_text.py <arXiv PDF> <paper.txt>`, then `python3 code/run_all.py <records folder> --paper-text <paper.txt>`.
The input layout is in `improved/README.md`.
