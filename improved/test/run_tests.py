"""Checks of the chain. They test the code; no number here is a result of the study.

  python3 test/run_tests.py <made-up records folder> [<paper text>] [--code CODE_DIR] [--checks FILE]
(paper text: default test/standin_tables.txt, a made-up stand-in for Tables A2 and A3; the tests need no text of the paper.)

1. A hand-built fixture (two scientists, twelve papers) whose variables are worked out by hand in this file.
2. The made-up records of test/make_fake.py: the pairs are checked against the records, recomputed here without the
   chain's code (first paper, AI flags, field of the first AI paper, later papers, distance of abstract vectors).
3. A generated file of pairs with a known coefficient: the estimator must recover it, and our two estimators agree.
Exit code = number of failed checks.
"""
import argparse
import importlib
import json
import itertools
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = []


def check(name, ok, ours, target):
    RESULTS.append(("PASS" if ok else "FAIL", name, ours, target))


def write(d, name, rows, cols):
    pd.DataFrame(rows, columns=cols).to_csv(os.path.join(d, name), sep="\t", index=False)


def fixture(d):
    W = ["work_id", "publication_year", "publication_date", "title", "abstract", "journal_field", "cited_by_count"]
    works = [
        ["W00", 2005, "2005-03-01", "Bone growth", "bone growth in rats", "Medicine", 3],
        ["W12", 2007, "2007-03-01", "Leaf cells", "leaf cells", "Biology", 3],
        ["W01", 2008, "2008-03-01", "Liver scans", "liver scans in adults", "Medicine", 15],
        ["W08", 2008, "2008-04-01", "Heart scans", "heart scans", "Medicine", 4],
        ["W05", 2009, "2009-03-01", "Compilers", "compilers", "Computer science", 2],
        ["W02", 2010, "2010-03-01", "Kidney tissue", "kidney tissue", "Medicine", 13],
        ["W06", 2011, "2011-03-01", "A random forest for leaves", "trees", "Biology", 2],
        ["W09", 2011, "2011-04-01", "Lung tissue", "lung tissue", "Medicine", 4],
        ["W03", 2013, "2013-03-01", "A deep learning reader of scans", "scans", "Medicine", 9],
        ["W10", 2013, "2013-04-01", "Skin tissue", "skin tissue", "Medicine", 1],
        ["W04", 2015, "2015-03-01", "Liver follow-up", "liver", "Medicine", 1],
        ["W11", 2016, "2016-03-01", "Heart follow-up", "heart", "Medicine", 1],
    ]
    A = ["work_id", "author_id", "institution_id", "country_code"]
    auth = [["W00", "X5", "I1", "FR"], ["W12", "X2", "I1", "US"], ["W01", "F", "I1", "US"], ["W01", "X5", "I1", "FR"],
            ["W08", "C", "I2", "US"], ["W05", "X1", "I1", "US"], ["W02", "F", "I1", "US"], ["W02", "X1", "I1", "US"],
            ["W02", "X2", "I1", "US"], ["W02", "X3", "I1", "US"], ["W06", "X2", "I1", "US"], ["W09", "C", "I2", "US"],
            ["W03", "F", "I1", "US"], ["W03", "X4", "I1", "DE"], ["W10", "C", "I2", "US"], ["W04", "F", "I1", "US"],
            ["W11", "C", "I2", "US"]]
    conc = [["W01", "Radiology", 1], ["W02", "Pathology", 1], ["W03", "Artificial intelligence", 1],
            ["W03", "Radiology", 1], ["W10", "Radiology", 1], ["W10", "Pathology", 1], ["W08", "Pathology", 1],
            ["W09", "Pathology", 1], ["W01", "Medicine", 0]]
    vec = {"W01": (1, 0), "W02": (0, 1), "W03": (1, 1), "W08": (1, 0), "W09": (1, 1), "W10": (0, 1)}
    write(d, "works.tsv", works, W)
    write(d, "authorships.tsv", auth, A)
    write(d, "work_concepts.tsv", conc, ["work_id", "concept", "level"])
    write(d, "institutions.tsv", [["I1", "Alpha"], ["I2", "Beta"]], ["institution_id", "city"])
    write(d, "shanghai.tsv", [["I1", 2012]], ["institution_id", "year"])
    write(d, "hpc_answers.tsv", [["Alpha", "Yes, the university of alpha has one."], ["Beta", "No, it has none."]],
          ["city", "answer"])
    write(d, "abstract_vectors.tsv", [[w, *vec[w]] if w in vec else [w, 1, 0.5] for w, *_ in works], ["work_id", "d1", "d2"])


def run_chain(code, inputs, paper, out):
    r = subprocess.run([sys.executable, "-I", os.path.join(code, "run_all.py"), inputs, "--paper-text", paper,
                        "--out", out], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def independent_flags(works, paper):
    sys.path.insert(0, CODE)
    import paper_lists
    terms = paper_lists.ai_terms(open(paper, encoding="utf-8", errors="replace").read())
    text = (works["title"].fillna("") + " " + works["abstract"].fillna("")).str.lower()
    is_ai = np.zeros(len(works), bool)
    for t in terms:  # one term at a time, whole words: a second way of flagging
        is_ai |= text.str.contains(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", regex=True).to_numpy()
    return is_ai


def main():
    global CODE
    ap = argparse.ArgumentParser()
    ap.add_argument("fake")
    ap.add_argument("paper", nargs="?", default=os.path.join(HERE, "standin_tables.txt"))
    ap.add_argument("--code", default=os.path.join(os.path.dirname(HERE), "code"))
    ap.add_argument("--checks")
    a = ap.parse_args()
    CODE = os.path.abspath(a.code)
    sys.path.insert(0, CODE)
    chain = importlib.import_module("chain")
    cfg = json.load(open(os.path.join(CODE, "settings.json")))
    tmp = tempfile.mkdtemp(prefix="t4482-")

    # 1. fixture -------------------------------------------------------------------------------------------------
    fx, fo = os.path.join(tmp, "fixture"), os.path.join(tmp, "fixture-out")
    os.makedirs(fx)
    fixture(fx)
    rc, log = run_chain(CODE, fx, a.paper, fo)
    if rc != 0 or "too few to estimate" not in log:
        check("fixture: chain runs", False, log.strip().splitlines()[-1][:80], "runs")
    p = pd.read_csv(os.path.join(fo, "pairs.tsv"), sep="\t") if os.path.exists(os.path.join(fo, "pairs.tsv")) else pd.DataFrame()
    pf = p[p["author_id"] == "F"].iloc[0] if len(p) and (p["author_id"] == "F").any() else None
    pc = p[p["author_id"] == "C"].iloc[0] if len(p) and (p["author_id"] == "C").any() else None
    check("fixture: F matched to C, one pair, F is 1 and C is 0", pf is not None and pc is not None and len(p) == 2
          and pf["y"] == 1 and pc["y"] == 0, f"{len(p)} rows", "2 rows, F=1, C=0")
    if pf is not None:
        got = [int(pf[v]) for v in ["n_domain_col", "n_cs_col", "n_ai_col", "n_newbie_col"]]
        check("fixture: F co-authors up to t-1 (domain, CS, AI, newbie)", got == [2, 1, 1, 1], got, [2, 1, 1, 1])
        check("fixture: F exploratory profile = distance of (1,0) and (0,1)", abs(pf["exploratory"] - 1.0) < 1e-9,
              round(pf["exploratory"], 6), 1.0)
        check("fixture: F citation stock 5 + 3", abs(pf["cit_stock"] - 8.0) < 1e-9, pf["cit_stock"], 8.0)
        check("fixture: F international share", abs(pf["intl_share"] - 0.5) < 1e-9, pf["intl_share"], 0.5)
        check("fixture: F proximity (commonness of Radiology with AI in 2013)", abs(pf["proximity"] - 1.0) < 1e-9,
              pf["proximity"], 1.0)
        check("fixture: F institution I1, Shanghai 1, HPC 1", (pf["institution_id"], pf["shanghai"], pf["hpc"]) == ("I1", 1, 1),
              (pf["institution_id"], pf["shanghai"], pf["hpc"]), ("I1", 1, 1))
    if pc is not None:
        check("fixture: C exploratory profile = distance of (1,0) and (1,1)", abs(pc["exploratory"] - (1 - 2 ** -0.5)) < 1e-9,
              round(pc["exploratory"], 6), round(1 - 2 ** -0.5, 6))
        check("fixture: C proximity 0, HPC 0", (pc["proximity"], pc["hpc"]) == (0.0, 0), (pc["proximity"], pc["hpc"]), (0.0, 0))
    if len(p):
        x = chain.transform(p, cfg)
        check("fixture: exploratory profile enters the regression raw", np.allclose(x["exploratory"], p["exploratory"]),
              list(np.round(x["exploratory"], 4)), list(np.round(p["exploratory"], 4)))
        check("fixture: counts enter as log(1 + x)", np.allclose(x["n_cs_col"], np.log1p(p["n_cs_col"])),
              list(np.round(x["n_cs_col"], 4)), list(np.round(np.log1p(p["n_cs_col"]), 4)))

    # 1b. affiliation case: Z publishes at I2 in 2009 and at I1 (twice) and I2 (once) in 2010; Z's co-authors are at I3
    ax = os.path.join(tmp, "affiliation")
    os.makedirs(ax)
    fixture(ax)
    wk = pd.read_csv(os.path.join(ax, "works.tsv"), sep="\t")
    extra = [["Z1", 2009, "2009-02-01", "Bone", "bone", "Medicine", 1], ["Z2", 2009, "2009-05-01", "Bone", "bone", "Medicine", 1],
             ["Z3", 2010, "2010-02-01", "Bone", "bone", "Medicine", 1], ["Z4", 2010, "2010-05-01", "Bone", "bone", "Medicine", 1],
             ["Z5", 2010, "2010-08-01", "Bone", "bone", "Medicine", 1]]
    pd.concat([wk, pd.DataFrame(extra, columns=wk.columns)]).to_csv(os.path.join(ax, "works.tsv"), sep="\t", index=False)
    au_ = pd.read_csv(os.path.join(ax, "authorships.tsv"), sep="\t", dtype=str, keep_default_na=False)
    rows_ = [["Z1", "Z", "I2", "US"], ["Z2", "Z", "I2", "US"], ["Z3", "Z", "I1", "US"], ["Z4", "Z", "I1", "US"], ["Z5", "Z", "I2", "US"]]
    rows_ += [[w_, f"Y{k}", "I3", "US"] for w_ in ["Z3", "Z4", "Z5"] for k in range(2)]
    pd.concat([au_, pd.DataFrame(rows_, columns=au_.columns)]).to_csv(os.path.join(ax, "authorships.tsv"), sep="\t", index=False)
    import paper_lists as pl_
    txt_ = open(a.paper, encoding="utf-8", errors="replace").read()
    R_ = chain.Records(chain.load(ax, cfg), cfg, pl_.ai_terms(txt_), pl_.hpc_patterns(txt_))
    got_ = R_.sthc("Z", 2012)["institution_id"]
    check("affiliation case: Z's own most frequent institution of the latest year before t (not co-authors', not earlier years)",
          got_ == "I1", got_, "I1")

    # 2. made-up records ---------------------------------------------------------------------------------------
    mo = os.path.join(tmp, "fake-out")
    rc, log = run_chain(CODE, a.fake, a.paper, mo)
    check("made-up records: chain runs", rc == 0, rc, 0)
    if rc == 0:
        p = pd.read_csv(os.path.join(mo, "pairs.tsv"), sep="\t")
        ctrl = p[p["y"] == 0]
        dup = int(ctrl["author_id"].duplicated().sum())
        check("made-up: no matched scientist used twice (switch: without replacement)", dup == 0, dup, 0)
        check("made-up: each pair has one focal (1) and one matched (0)",
              bool((p.groupby("pair_id")["y"].agg(["sum", "count"]) == [1, 2]).all().all()), "", "")
        # independent recomputation from the raw files
        w = pd.read_csv(os.path.join(a.fake, "works.tsv"), sep="\t", dtype={"abstract": str, "title": str})
        w["is_ai"] = independent_flags(w, a.paper)
        au = pd.read_csv(os.path.join(a.fake, "authorships.tsv"), sep="\t")[["work_id", "author_id"]].drop_duplicates()
        m = au.merge(w, on="work_id").sort_values(["author_id", "publication_date", "work_id"])
        m = m[m["publication_year"] <= 2020]
        first = m.groupby("author_id").first()
        bad = {"first year": 0, "first field": 0, "control used AI": 0, "control has CS": 0,
               "no non-AI paper in t in the AI field": 0, "no later paper": 0, "focal t is not the first AI year": 0,
               "fewer than 2 prior papers": 0}
        by = dict(tuple(m.groupby("author_id")))
        for pid, g in p.groupby("pair_id"):
            f, c = g[g["y"] == 1].iloc[0], g[g["y"] == 0].iloc[0]
            t = int(f["t"])
            pf_, pc_ = by[f["author_id"]], by[c["author_id"]]
            bad["first year"] += first.loc[f["author_id"], "publication_year"] != first.loc[c["author_id"], "publication_year"]
            bad["first field"] += first.loc[f["author_id"], "journal_field"] != first.loc[c["author_id"], "journal_field"]
            bad["control used AI"] += bool(pc_["is_ai"].any())
            bad["control has CS"] += bool((pc_["journal_field"] == "Computer science").any())
            ai_field = pf_[pf_["is_ai"]].iloc[0]["journal_field"]
            bad["focal t is not the first AI year"] += int(pf_[pf_["is_ai"]]["publication_year"].min()) != t
            bad["no non-AI paper in t in the AI field"] += not ((pc_["publication_year"] == t) & ~pc_["is_ai"]
                                                                & (pc_["journal_field"] == ai_field)).any()
            bad["no later paper"] += not (pc_["publication_year"] > t).any() or not (pf_["publication_year"] > t).any()
            bad["fewer than 2 prior papers"] += (pf_["publication_year"] < t).sum() < 2 or (pc_["publication_year"] < t).sum() < 2
        for k, v in bad.items():
            check(f"made-up, recomputed from the records: pairs with {k}", v == 0, int(v), 0)
        # exploratory recomputed from the vectors, for every row
        vec = pd.read_csv(os.path.join(a.fake, "abstract_vectors.tsv"), sep="\t").set_index("work_id")
        worst = 0.0
        for r in p.itertuples():
            ids = [x for x in by[r.author_id][by[r.author_id]["publication_year"] < r.t]["work_id"] if x in vec.index]
            v = vec.loc[ids].to_numpy()
            v = v / np.linalg.norm(v, axis=1, keepdims=True)
            iu = np.triu_indices(len(v), 1)
            worst = max(worst, abs(float(np.mean(1 - (v @ v.T)[iu])) - r.exploratory))
        check("made-up: exploratory profile equals the mean pairwise cosine distance (largest gap)", worst < 1e-9,
              f"{worst:.2e}", "< 1e-9")
        # affiliation recomputed from the authorships: the scientist's own rows, latest year before t with one,
        # most frequent institution, ties to the lowest id
        aus = pd.read_csv(os.path.join(a.fake, "authorships.tsv"), sep="\t", dtype=str, keep_default_na=False)
        aus = aus[aus["institution_id"] != ""].merge(w[["work_id", "publication_year"]], on="work_id")
        own = dict(tuple(aus.groupby("author_id")))
        bad_inst = 0
        for r in p.itertuples():
            want, g = None, own.get(r.author_id)
            if g is not None:
                g = g[g["publication_year"] < r.t]
                if len(g):
                    k = g[g["publication_year"] == g["publication_year"].max()]["institution_id"].value_counts()
                    want = sorted(k[k == k.max()].index)[0]
            got = r.institution_id if isinstance(r.institution_id, str) else None
            bad_inst += got != want
        check("made-up, recomputed from the records: rows whose institution is not the scientist's own (latest prior year)",
              bad_inst == 0, bad_inst, 0)
        # proximity recomputed: commonness of Lee, Walsh and Wang (2015) from counts of concept pairs in year t
        ai_c = cfg["ai_concept"]
        con = pd.read_csv(os.path.join(a.fake, "work_concepts.tsv"), sep="\t", dtype=str)
        con = con[con["level"] == "1"].merge(w[["work_id", "publication_year"]], on="work_id")
        wc = con.groupby("work_id")["concept"].apply(lambda s_: sorted(set(s_))).to_dict()
        wy = con.groupby("work_id")["publication_year"].first().to_dict()
        common = {}
        for yr_ in sorted(set(int(x) for x in p["t"])):
            pc = Counter()
            for wid, cs_ in wc.items():
                if wy[wid] == yr_:
                    pc.update(itertools.combinations(cs_, 2))
            n_all, n_i = sum(pc.values()), Counter()
            for (x1, x2), k in pc.items():
                n_i[x1] += k
                n_i[x2] += k
            common[yr_] = {(x2 if x1 == ai_c else x1): k * n_all / (n_i[x1] * n_i[x2]) for (x1, x2), k in pc.items() if ai_c in (x1, x2)}
        worst_p = 0.0
        for r in p.itertuples():
            ids = by[r.author_id][by[r.author_id]["publication_year"] < r.t]["work_id"]
            cs_ = {c for x in ids for c in wc.get(x, []) if c != ai_c}
            worst_p = max(worst_p, abs(max(common[int(r.t)].get(c, 0.0) for c in cs_) - r.proximity))
        check("made-up: proximity equals the commonness recomputed from counts of concept pairs (largest gap)",
              worst_p < 1e-9, f"{worst_p:.2e}", "< 1e-9")
        t3 = pd.read_csv(os.path.join(mo, "table3.tsv"), sep="\t")
        e = t3[(t3["model"] == "(4) Full") & (t3["variable"] == "Exploratory profile")].iloc[0]
        check("made-up: exploratory coefficient is positive (the regularity built into the made-up records)",
              e["coefficient"] > 0, round(e["coefficient"], 3), "> 0")
        check("made-up: observations = 2 x pairs", int(e["observations"]) == 2 * p["pair_id"].nunique(),
              int(e["observations"]), 2 * p["pair_id"].nunique())

    # 3. estimator on generated pairs with a known coefficient ------------------------------------------------
    rng = np.random.default_rng(11)
    beta = np.array([0.9, -0.5, 0.3])
    n = 4000
    xa, xb = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    a_adopts = rng.random(n) < 1 / (1 + np.exp(-(xa - xb) @ beta))
    rows = []
    for i in range(n):
        rows.append([i + 1, int(a_adopts[i]), *xa[i]])
        rows.append([i + 1, int(not a_adopts[i]), *xb[i]])
    g = pd.DataFrame(rows, columns=["pair_id", "y", "v1", "v2", "v3"])
    r = chain.clogit(g, ["v1", "v2", "v3"], cfg)
    est = np.array([r["coef"][k] for k in ["v1", "v2", "v3"]])
    se = np.array([r["se"][k] for k in ["v1", "v2", "v3"]])
    check("generated pairs: coefficients within 4 standard errors of the planted ones (0.9, -0.5, 0.3)",
          bool(np.all(np.abs(est - beta) < 4 * se)), list(np.round(est, 3)), list(beta))
    b2, se2 = chain.pair_logit(g, ["v1", "v2", "v3"])
    check("generated pairs: statsmodels conditional logit = our logit on differences (largest gap)",
          float(np.max(np.abs(est - b2))) < 1e-6 and np.allclose(se, se2, atol=1e-6),
          f"{np.max(np.abs(est - b2)):.1e}", "< 1e-6")
    check("generated pairs: odds ratios are exp(coefficient)",
          np.allclose([r["odds_ratio"][k] for k in ["v1", "v2", "v3"]], np.exp(b2), rtol=1e-6), "", "")

    # 4. lists read from the paper ----------------------------------------------------------------------------
    import paper_lists
    txt = open(a.paper, encoding="utf-8", errors="replace").read()
    pats = paper_lists.hpc_patterns(txt)
    labs = [chain.hpc_label(s, pats, 0) for s in ["Yes, the university of x has one.", "No, it does not.",
                                                  "The weather is fine."]]
    check("HPC answers labelled with the paper's expressions (yes, no, unclear)", labs == [1, 0, 0], labs, [1, 0, 0])
    check("AI terms read from Table A2", len(paper_lists.ai_terms(txt)) > 0, len(paper_lists.ai_terms(txt)), "> 0")

    nfail = sum(r[0] == "FAIL" for r in RESULTS)
    lines = ["\t".join(str(x) for x in r) for r in RESULTS]
    lines.append(f"{len(RESULTS) - nfail} of {len(RESULTS)} checks passed")
    if a.checks:
        open(a.checks, "w").write("result\tcheck\tours\ttarget\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(nfail)


if __name__ == "__main__":
    main()
