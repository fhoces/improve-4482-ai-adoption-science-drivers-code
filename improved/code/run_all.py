"""One command for the whole chain.

  python3 code/run_all.py <inputs folder> [--paper-text FILE] [--settings FILE] [--out FOLDER]

<inputs folder> holds the OpenAlex-shaped records (works, authorships, work_concepts, institutions), shanghai.tsv,
hpc_answers.tsv and, with embedding = file, abstract_vectors.tsv. --paper-text is the plain text of the arXiv paper
(version 2), from which the AI terms (Table A2) and the HPC expressions (Table A3) are read; default <inputs>/paper.txt.
Writes to --out (default: out/ beside code/): table3.tsv, pairs.tsv, focal.tsv, summary.txt, choices.tsv.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain  # noqa: E402
import paper_lists  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--paper-text")
    ap.add_argument("--settings", default=os.path.join(HERE, "settings.json"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "out"))
    a = ap.parse_args(argv)
    cfg = json.load(open(a.settings))
    ptxt = a.paper_text or os.path.join(a.inputs, "paper.txt")
    if not os.path.exists(ptxt):
        raise SystemExit(f"missing paper text: {ptxt} (make it with code/paper_text.py from the arXiv PDF)")
    text = open(ptxt, encoding="utf-8", errors="replace").read()
    terms, pats = paper_lists.ai_terms(text), paper_lists.hpc_patterns(text)
    if not terms or not pats:
        raise SystemExit("could not read Table A2 or Table A3 from the paper text")
    os.makedirs(a.out, exist_ok=True)

    d = chain.load(a.inputs, cfg)
    R = chain.Records(d, cfg, terms, pats)
    foc, pairs = chain.build_pairs(R)
    if pairs.empty:
        raise SystemExit("no matched pairs")
    foc.to_csv(os.path.join(a.out, "focal.tsv"), sep="\t", index=False)
    pairs.to_csv(os.path.join(a.out, "pairs.tsv"), sep="\t", index=False)
    x = chain.transform(pairs, cfg)
    if pairs["pair_id"].nunique() <= len(chain.ALL_VARS):
        print(f"{pairs['pair_id'].nunique()} pairs: too few to estimate 12 coefficients; pairs.tsv written, no table3.tsv")
        return
    rows = []
    for name, cols in chain.MODELS.items():
        r = chain.clogit(x, cols, cfg)
        for v in cols:
            rows.append([name, chain.LABELS[v], f"{r['coef'][v]:.6f}", f"{r['se'][v]:.6f}", f"{r['odds_ratio'][v]:.6f}",
                         r["nobs"], f"{r['loglik']:.3f}", f"{r['lr']:.3f}"])
    with open(os.path.join(a.out, "table3.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["model", "variable", "coefficient", "se", "odds_ratio", "observations", "log_likelihood", "lr_test"])
        w.writerows(rows)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write(f"AI terms read from the paper: {len(terms)}; HPC expressions: {len(pats)} "
                f"({sum(l == 'Yes' for l, _ in pats)} Yes, {sum(l == 'No' for l, _ in pats)} No)\n")
        f.write(f"focal scientists: {len(foc)}; matched pairs: {pairs['pair_id'].nunique()}; observations: {len(pairs)}\n")
        main_row = [r for r in rows if r[0] == "(4) Full" and r[1] == "Exploratory profile"][0]
        f.write(f"Exploratory profile, full model: coefficient {main_row[2]}, se {main_row[3]}\n")
    places = {}
    with open(os.path.join(HERE, "choices_places.tsv")) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            places[r["switch"]] = r
    with open(os.path.join(a.out, "choices.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["switch", "value_used", "place_in_paper", "why"])
        for k, v in cfg.items():
            if k.startswith("_"):
                continue
            p = places.get(k, {"place": "", "why": ""})
            w.writerow([k, json.dumps(v), p["place"], p["why"]])
    print(open(os.path.join(a.out, "summary.txt")).read(), end="")


if __name__ == "__main__":
    main()
