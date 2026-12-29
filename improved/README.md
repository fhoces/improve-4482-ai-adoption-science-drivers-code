# Drivers and Barriers of AI Adoption and Use in Scientific Research (Bianchini, Müller and Pelletier): code written from the paper

The report is [../IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

## What each file does

- `code/run_all.py`: one command for the chain; writes `out/focal.tsv`, `out/pairs.tsv`, `out/table3.tsv`, `out/summary.txt`, `out/choices.tsv`.
- `code/chain.py`: AI and computer-science flags, focal scientists (Figure 1), the twelve variables up to the year before adoption (pages 16
  to 19), exact matching (page 22), conditional logit (pages 20 to 21), all four columns of Table 3.
- `code/paper_lists.py`: reads Tables A2 and A3 from the plain-text copy of the paper at run time. `code/paper_text.py`: makes that copy.
- `code/settings.json`: every open choice; `code/choices_places.tsv`: the place in the paper of each.
- `test/make_fake.py`, `test/run_tests.py`, `test/planted.py`, `test/standin_tables.txt`: made-up records, checks, planted errors, and the
  made-up stand-in for Tables A2 and A3. `test/targets.tsv`: the printed numbers, for whoever holds the real records; no code reads it.

## Input layout (one folder, tab-separated, with a header)

- `works.tsv`: work_id, publication_year, publication_date, title, abstract (as text), journal_field (level-0 concept of the journal), cited_by_count.
- `authorships.tsv`: work_id, author_id, institution_id (blank allowed), country_code (blank allowed).
- `work_concepts.tsv`: work_id, concept, level (0 or 1).
- `institutions.tsv`: institution_id, city. `shanghai.tsv`: institution_id, year listed. `hpc_answers.tsv`: city, answer.
- `abstract_vectors.tsv` (with embedding = file): work_id, then one column per dimension. With embedding = word2vec the vectors are trained
  locally from the abstracts.
