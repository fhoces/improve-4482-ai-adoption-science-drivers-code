"""Made-up records in the shape of OpenAlex, for testing the chain only. No number made from them is a result of the study.

  python3 test/make_fake.py <out folder> [<paper text>] [--authors 4000] [--seed 7]
(paper text: default test/standin_tables.txt, a made-up stand-in for Tables A2 and A3.)

Shape: works (one row per paper, year and date, title, abstract, journal field, citation count of the snapshot),
authorships (one row per author and paper, institution and country, some blank), level-0 and level-1 concepts,
institutions with cities, a Shanghai list by year, one made-up answer text per city, and abstract vectors.
Nothing here is a printed value of the paper. The AI terms are read from the tables file (the made-up stand-in by default), like the chain does.
Built-in regularity: a wider spread of an author's topics (vectors further apart) raises the chance to start using AI,
so the chain should find a positive coefficient on the exploratory profile. Its size means nothing.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code"))
import paper_lists  # noqa: E402

FIELDS = ["Medicine", "Biology", "Chemistry", "Physics", "Computer science"]
L1 = ["Artificial intelligence", "Pathology", "Radiology", "Genetics", "Biochemistry", "Organic chemistry",
      "Optics", "Quantum mechanics", "Statistics", "Pattern recognition", "Ecology", "Surgery"]
WORDS = [f"w{i}" for i in range(300)]
ANSWERS_YES = ["Yes, the university of {c} has a high-performance computing centre.",
               "The university of {c} has a high performance computing cluster."]
ANSWERS_NO = ["No, the university of {c} does not have one.", "There is no information available on {c}."]
ANSWERS_UNCLEAR = ["Several groups in {c} work on computing."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("paper_text", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "standin_tables.txt"))
    ap.add_argument("--authors", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    terms = paper_lists.ai_terms(open(a.paper_text, encoding="utf-8", errors="replace").read())
    os.makedirs(a.out, exist_ok=True)

    n_inst, n_city, dim = 40, 25, 16
    cities = [f"City{i:02d}" for i in range(n_city)]
    inst = pd.DataFrame({"institution_id": [f"I{i:03d}" for i in range(n_inst)],
                         "city": [cities[i % n_city] for i in range(n_inst)]})
    countries = ["US", "FR", "DE", "CN", "IT", "GB"]

    N = a.authors
    aid = np.array([f"A{i:05d}" for i in range(N)])
    first = rng.integers(1979, 2010, N)
    last = np.minimum(first + rng.integers(4, 40, N), 2022)
    field = rng.choice(FIELDS, N, p=[0.45, 0.3, 0.1, 0.07, 0.08])
    home = rng.integers(0, n_inst, N)
    country = rng.choice(countries, N)
    spread = rng.uniform(0.2, 1.6, N)
    center = rng.normal(size=(N, dim))
    # start of AI use: more likely for a wide spread of topics (the built-in regularity)
    inst_ai = rng.uniform(-1.0, 1.0, n_inst)
    p_adopt = 1 / (1 + np.exp(-(-1.3 + 1.5 * (spread - 0.9) + inst_ai[home])))
    adopt_year = np.where(rng.random(N) < p_adopt, rng.integers(2008, 2021, N), 9999)

    works, auths, concepts, vecs = [], [], [], []
    wid = 0
    for i in range(N):
        for y in range(first[i], last[i] + 1):
            for _ in range(rng.poisson(0.9) + (1 if y == first[i] else 0)):
                wid += 1
                w = f"W{wid:07d}"
                act = (first <= y) & (last >= y)
                local = np.flatnonzero(act & (home == home[i]))
                active = local if (len(local) > 3 and rng.random() < 0.7) else np.flatnonzero(act)
                co = rng.choice(active, size=min(len(active), rng.integers(0, 3)), replace=False)
                team = [i] + [int(c) for c in co if c != i]
                is_ai = y >= adopt_year[i] and rng.random() < 0.45
                f = field[i] if rng.random() < 0.85 else rng.choice(FIELDS[:4])
                words = list(rng.choice(WORDS, rng.integers(25, 60)))
                title = f"Study of {rng.choice(WORDS)} in {f.lower()}"
                if is_ai:
                    title = f"A {rng.choice(terms)} approach to {rng.choice(WORDS)}"
                abstract = "" if rng.random() < 0.06 else " ".join(words)
                works.append([w, y, f"{y}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}", title, abstract, f,
                              int(rng.poisson(2 + 1.5 * (2022 - y)))])
                for pos, j in enumerate(team):
                    blank = rng.random() < 0.05
                    auths.append([w, aid[j], "" if blank else inst["institution_id"][home[j]],
                                  "" if rng.random() < 0.03 else country[j], pos + 1])
                c1 = list(rng.choice(L1[1:], rng.integers(1, 3), replace=False))
                if is_ai and rng.random() < 0.8:
                    c1.append(L1[0])
                concepts += [[w, c, 1] for c in c1] + [[w, f, 0]]
                if abstract:
                    vecs.append([w] + list(center[i] + spread[i] * rng.normal(size=dim)))

    pd.DataFrame(works, columns=["work_id", "publication_year", "publication_date", "title", "abstract",
                                 "journal_field", "cited_by_count"]).to_csv(os.path.join(a.out, "works.tsv"), sep="\t", index=False)
    pd.DataFrame(auths, columns=["work_id", "author_id", "institution_id", "country_code", "author_position"]).to_csv(
        os.path.join(a.out, "authorships.tsv"), sep="\t", index=False)
    pd.DataFrame(concepts, columns=["work_id", "concept", "level"]).to_csv(os.path.join(a.out, "work_concepts.tsv"), sep="\t", index=False)
    inst.to_csv(os.path.join(a.out, "institutions.tsv"), sep="\t", index=False)
    sh = [[inst["institution_id"][k], y] for k in rng.choice(n_inst, 6, replace=False) for y in range(2003, 2021)]
    pd.DataFrame(sh, columns=["institution_id", "year"]).to_csv(os.path.join(a.out, "shanghai.tsv"), sep="\t", index=False)
    ans = []
    for c in cities:
        r = rng.random()
        pool = ANSWERS_YES if r < 0.6 else ANSWERS_NO if r < 0.9 else ANSWERS_UNCLEAR
        ans.append([c, pool[rng.integers(len(pool))].format(c=c)])
    pd.DataFrame(ans, columns=["city", "answer"]).to_csv(os.path.join(a.out, "hpc_answers.tsv"), sep="\t", index=False)
    pd.DataFrame(vecs, columns=["work_id"] + [f"d{k + 1}" for k in range(dim)]).to_csv(
        os.path.join(a.out, "abstract_vectors.tsv"), sep="\t", index=False, float_format="%.6f")
    print(f"made-up records: {N} authors, {len(works)} works, {len(auths)} authorships -> {a.out}")


if __name__ == "__main__":
    main()
