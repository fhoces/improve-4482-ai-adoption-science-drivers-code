# Improvement report: Drivers and Barriers of AI Adoption and Use in Scientific Research

| | |
|---|---|
| Study | Drivers and Barriers of AI Adoption and Use in Scientific Research |
| Authors | Stefano Bianchini, Moritz Müller and Pierre Pelletier, 2024 (journal version 2025) |
| Version used | arXiv 2312.09843, version 2 of 22 February 2024, https://arxiv.org/abs/2312.09843v2 |
| Census score before | 3 of 7: the method is described in detail (scientists who start to use AI found in a public database of papers, paired with similar scientists who do not, compared in a regression whose variables are defined one by one); no code or data published |
| Census score after | 4 of 7: code of ours, written from the paper, from records of the shape the paper describes to the matched pairs and the regression of Table 3; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Claude Opus (build) and a second Claude Opus agent (check), under the census project's improvement protocol |
| Cost | 6.66 dollars at API list prices: 3.32 for the searches, the code and its checks and 3.34 for the second check and this repository |

## 1. Summary
The paper describes how its sample, its twelve variables and its regression are built, but the authors published no code and no data. This repository adds code that goes from publication records shaped like those of OpenAlex to the matched pairs and the conditional logit of Table 3, with every choice the paper leaves open as a named setting. It was tested only on made-up files, so it gives no number of the study: it is a ready chain for anyone who holds the records.

## 2. What the authors published
The paper (arXiv version 2) has no link to code or data. The page of the 2025 journal version (Technological Forecasting and Social Change 220, 124303) says that data are available on request. Searched on 29 December 2026: Crossref (no linked dataset), the journal's supplementary file (read in full: tables of the 2025 version, no code, no data, no settings of the word embedding), DataCite (no package), GitHub (two searches, nothing), Zenodo (nothing). The census search of 25 December 2026 had also found nothing on the authors' pages and their GitHub accounts. OSF and Harvard Dataverse could not be searched: OSF refuses scripts, and Harvard Dataverse was out of service.

## 3. What was improved
`code/` holds the chain. `run_all.py` runs it in one command. `paper_lists.py` reads the AI terms of Table A2 and the expressions of Table A3 at run time from a plain-text copy of the paper that the user supplies (`--paper-text`); none of them is typed into the code, and the chain stops with a message when the file is missing. `chain.py` flags AI and computer-science papers, finds the scientists the paper studies (first paper after 1980, first AI paper from 2012 to 2020, two papers before it and one after), computes the twelve variables on papers up to the year before the first AI paper, pairs each scientist with a non-user of the same first-paper year and field, as page 22 describes, and fits the conditional logit of Table 3, all four columns. The step that the paper ran with a paid question-answering service (whether an institution has high-performance computing) reads the answers from a file and calls no model. The exploratory profile is the average cosine distance between the abstracts of earlier papers; the abstract vectors come from a file (the default), or from a free Word2Vec model trained locally with gensim defaults, never from a paid model.

`code/settings.json` holds every open choice; `out/choices.tsv` gives each with its place in the paper.

`test/` holds the generator of made-up files (`make_fake.py`), the checks (`run_tests.py`), the planted errors (`planted.py`) and `standin_tables.txt`, a made-up stand-in for Tables A2 and A3 in their printed layout. The tests and the generator use the stand-in by default, so they need no text of the paper.

## 4. How it was checked
- A hand-built case of two scientists and twelve papers, whose variables were worked out by hand: co-author counts by kind, exploratory profile, citation stock, international share, proximity to AI, institution, Shanghai and HPC values. All agree.
- A second hand-built case for the affiliation: a scientist whose own most frequent institution in the latest year before adoption differs from that of an earlier year and from that of her co-authors.
- On made-up records of 4,000 scientists: every pair is checked again from the records with separate code (same first year and field, the matched scientist never used AI and has no computer-science paper, has a non-AI paper in the year and field of the first AI paper, and a later paper; two earlier papers each). The exploratory profile, the institution and the proximity to AI of every row are recomputed from the records. All pass.
- On a generated file of 4,000 pairs with known coefficients, the estimator recovers them within four standard errors, and a second estimator of ours (a logit on the within-pair differences) gives the same coefficients and standard errors.
- Fourteen planted errors, each in a fresh copy of the code: variables measured up to the year of adoption instead of the year before; the adoption year shifted by one; pairs matched with replacement; the exploratory profile standardised twice; odds ratios reported as coefficients; coefficients reported as odds ratios; a matched scientist allowed an AI paper; the field of the first paper dropped from the match; proximity computed from counts of papers instead of counts of concept pairs; co-authors' institutions counted as the scientist's; the earliest year instead of the latest; the least frequent institution; a matched scientist from the next cohort; citations counted up to the adoption year. All fourteen make the checks fail.
- Second check by a separate agent. It wrote its own matching and conditional logit from the paper, before reading this code, and ran it on the same made-up records. The sets of eligible matches agree for all 220 focal scientists; the exploratory profile, the co-author count, the citation stock and the proximity agree to 1e-15 where the two pair files overlap; its estimator gives the same coefficients and log likelihood on this code's pairs. It found one error: the affiliation counted the institutions of co-authors on the scientist's papers, not her own. Fixed. On the made-up records this changed the institution of 14 of 246 rows and moved the exploratory coefficient from 3.337 to 3.390 (a number of made-up data, with no meaning). Three planted errors on proximity and affiliation first passed the checks; the two new checks above were added and catch them.
- A rerun from a clean copy in a new folder gave identical files.
Results are in `out/checks.txt` and `out/planted.txt`.

## 5. What it does not do
It gives no number of the study: it never ran on the authors' records, and the numbers in `out/` come from made-up files and mean nothing. It does not download OpenAlex. It does not reproduce the answers about high-performance computing (a paid service) or the Shanghai lists by year. The word-embedding settings of the authors are unknown, so the exploratory profile of a new run may differ from theirs even on the same records. Table 4 (re-use of AI) and the tables by field are not built.

## 6. Choices the paper does not state
The main ones: how ties among possible matches are broken (random, with a fixed seed) and whether a non-user can be matched twice (no); how many earlier papers a matched scientist needs (two, as the exploratory profile needs two); which affiliation counts (the paper does not say: ours is the scientist's own most frequent institution in the latest year before adoption that has one, ties to the lowest id); the Word2Vec settings and how word vectors make an abstract vector (gensim defaults, mean of word vectors); logs as log(1 + x) for counts and citations, with the exploratory profile and the shares entered raw (Tables 2 and A4 print the same means for them).

Proximity to AI: the paper names the commonness score of Lee, Walsh and Wang (2015) for pairs of level-1 concepts by year, and the earlier concept of the scientist closest to "Artificial intelligence" in the year of adoption. Our reading: commonness = N_ij x N / (N_i x N_j), where N_ij counts papers of that year that carry both concepts, N_i counts the concept pairs that include concept i and N counts all concept pairs of that year; the scientist's concepts are those of her papers up to the year before adoption, the AI concept itself left out; a concept never paired with AI scores 0. The paper does not say whether it scaled the score.

Table A2 prints 46 terms where the text says 47, and Table A3 prints 22 expressions where the text says 16; the code reads the tables as printed. All choices: `out/choices.tsv`.

## 7. How to get the data
OpenAlex (openalex.org) is public: works with title, abstract (given as an inverted index, to be turned into text), year, date, citation count and the level-0 concept of the journal; authorships with institution and country; level-1 concepts of each work. The paper used the snapshot of August 2022. The Shanghai ranking lists are public by year. The answers on high-performance computing came from the Perplexity service, which the authors queried for 12,500 cities; they are not public. The authors' journal page says data are available on request. The repository holds no data.

## 8. How to run it
From the folder `improved/`. Python 3.11 with pandas, numpy and statsmodels; PyMuPDF to make the paper's text; gensim only for the Word2Vec mode.
- `python3 test/make_fake.py test/fake` (made-up records, from the stand-in tables)
- `python3 code/run_all.py test/fake --paper-text test/standin_tables.txt` (the chain on made-up records)
- `python3 test/run_tests.py test/fake` and `python3 test/planted.py test/fake`
- With real records: `python3 code/paper_text.py <arXiv PDF> <paper.txt>`, then `python3 code/run_all.py <records folder> --paper-text <paper.txt>`

## 9. Files
`code/`: the chain, its settings and the places of the choices. `test/`: generator, checks, planted errors, the made-up stand-in tables, and `targets.tsv` with the printed numbers for whoever runs the chain on the real records (main number: 1.574, standard error 0.193, 47,836 observations, Table 3, column 4); no code reads it. `out/`: outputs on made-up files and the check results.
