"""Plant one error at a time in a copy of code/ and see that test/run_tests.py fails on it.

  python3 test/planted.py <made-up records folder> [<paper text>] [--out FILE]   (default: test/standin_tables.txt)
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")

PLANTS = [
    ("P1 treatment year shifted: variables measured up to t, not t - 1",
     'prior = p[p["year"] <= t - 1]', 'prior = p[p["year"] <= t]'),
    ("P1b treatment year shifted: t set one year after the first AI paper",
     '"author_id": a, "t": t,', '"author_id": a, "t": t + 1,'),
    ("P2 pairs matched with replacement while the switch says without",
     'if not cfg["match_replacement"]:', 'if False:'),
    ("P3 exploratory profile standardised twice",
     'if cfg["standardize_exploratory"]:', 'for _ in range(2):'),
    ("P4 odds ratio reported as the coefficient",
     'shown = b if cfg["report_scale"] == "coefficient" else np.exp(b)', 'shown = np.exp(b)'),
    ("P4b coefficient reported as the odds ratio",
     '"odds_ratio": dict(zip(cols, np.exp(b)))', '"odds_ratio": dict(zip(cols, b))'),
    ("P5 wrong filter: a matched scientist may have an AI paper",
     'if b in R.ever_ai or b in R.ever_cs', 'if b in R.ever_cs'),
    ("P6 wrong match key: field of the first paper left out",
     'for b in R.cohort.get((f["first_year"], f["first_field"]), []):',
     'for b in [x for (fy, ff), L in R.cohort.items() if fy == f["first_year"] for x in L]:'),
    ("P7 proximity: commonness from counts of papers, not of concept pairs",
     """            for x, y in itertools.combinations(cs, 2):
                n += 1
                ni[x] += 1
                ni[y] += 1
                nij[frozenset((x, y))] += 1""",
     """            if len(cs) >= 2:
                n += 1
                for x in cs:
                    ni[x] += 1
            for x, y in itertools.combinations(cs, 2):
                nij[frozenset((x, y))] += 1"""),
    ("P8 affiliation: co-authors' institutions counted as the scientist's",
     'self.work_inst = a[a["institution_id"] != ""].groupby(["work_id", "author_id"])["institution_id"].apply(list).to_dict()',
     'self.work_inst = {(wk, au): ins[wk] for ins in [a[a["institution_id"] != ""].groupby("work_id")["institution_id"]'
     '.apply(list).to_dict()] for wk, au in zip(a["work_id"], a["author_id"]) if wk in ins}'),
    ("P9 affiliation: earliest year before t, not latest",
     'for y in sorted(pool["year"].unique(), reverse=True):', 'for y in sorted(pool["year"].unique()):'),
    ("P10 affiliation: least frequent institution",
     "top = max(cnt.values())", "top = min(cnt.values())"),
    ("P11 matched scientist drawn from the next cohort",
     'R.cohort.get((f["first_year"], f["first_field"]), [])', 'R.cohort.get((f["first_year"] + 1, f["first_field"]), [])'),
    ("P12 citations counted up to the adoption year",
     "max(t - 1 - y + off, 0)", "max(t - y + off, 0)"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fake")
    ap.add_argument("paper", nargs="?", default=os.path.join(HERE, "standin_tables.txt"))
    ap.add_argument("--out")
    a = ap.parse_args()
    lines, caught = [], 0
    for name, old, new in PLANTS:
        tmp = tempfile.mkdtemp(prefix="p4482-")
        code = os.path.join(tmp, "code")
        shutil.copytree(CODE, code, ignore=shutil.ignore_patterns("__pycache__"))
        src = open(os.path.join(code, "chain.py")).read()
        if src.count(old) != 1:
            lines.append(f"NOT PLANTED\t{name}\tthe line to change was not found once")
            continue
        open(os.path.join(code, "chain.py"), "w").write(src.replace(old, new))
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "run_tests.py"), a.fake, a.paper, "--code", code],
                           capture_output=True, text=True)
        fails = [ln.split("\t")[1] for ln in r.stdout.splitlines() if ln.startswith("FAIL")]
        ok = r.returncode != 0
        caught += ok
        lines.append(f"{'CAUGHT' if ok else 'MISSED'}\t{name}\t{len(fails)} checks failed: " + "; ".join(fails[:3]))
        shutil.rmtree(tmp)
    lines.append(f"{caught} of {len(PLANTS)} planted errors caught")
    if a.out:
        open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(len(PLANTS) - caught)


if __name__ == "__main__":
    main()
