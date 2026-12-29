"""From OpenAlex-shaped records to Table 3 of Bianchini, Mueller and Pelletier (arXiv 2312.09843 v2): our code, written
from the paper (sections 3.1 to 3.3.1, pages 14 to 23), never run on the authors' data.

Steps: flag AI and computer-science papers; find focal scientists (Figure 1); compute the 12 STHC variables up to t - 1
(pages 16 to 19); match each focal scientist to a non-user (page 22); conditional logit on the pairs (pages 20 to 21).
Every choice the paper leaves open is a key of settings.json.
"""
import itertools
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

VARS_INST = ["ai_inst_spe", "inst_cit", "shanghai", "hpc"]
VARS_SOCIAL = ["n_domain_col", "n_cs_col", "n_ai_col", "n_newbie_col"]
VARS_INDIV = ["exploratory", "cit_stock", "intl_share", "proximity"]
ALL_VARS = VARS_INST + VARS_SOCIAL + VARS_INDIV
LABELS = {"ai_inst_spe": "AI inst. spe.", "inst_cit": "Inst. cit.", "shanghai": "Shanghai ranked", "hpc": "HPC",
          "n_domain_col": "# Domain col.", "n_cs_col": "# CS col.", "n_ai_col": "# AI col.",
          "n_newbie_col": "# Newbies col.", "exploratory": "Exploratory profile", "cit_stock": "Citation stock",
          "intl_share": "% International pub.", "proximity": "Proximity to AI"}
MODELS = {"(1) Institutional": VARS_INST, "(2) Social": VARS_SOCIAL, "(3) Individual": VARS_INDIV, "(4) Full": ALL_VARS}

NEEDED = {
    "works.tsv": ["work_id", "publication_year", "publication_date", "title", "abstract", "journal_field", "cited_by_count"],
    "authorships.tsv": ["work_id", "author_id", "institution_id", "country_code"],
    "work_concepts.tsv": ["work_id", "concept", "level"],
    "institutions.tsv": ["institution_id", "city"],
    "shanghai.tsv": ["institution_id", "year"],
    "hpc_answers.tsv": ["city", "answer"],
}


# ---------------------------------------------------------------- inputs
def load(inputs, cfg):
    d = {}
    for name, cols in NEEDED.items():
        path = os.path.join(inputs, name)
        if not os.path.exists(path):
            raise SystemExit(f"missing input: {path}")
        df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        miss = [c for c in cols if c not in df.columns]
        if miss:
            raise SystemExit(f"{name}: missing columns {miss}")
        d[name[:-4]] = df
    w = d["works"]
    w["publication_year"] = w["publication_year"].astype(int)
    w["cited_by_count"] = pd.to_numeric(w["cited_by_count"], errors="coerce").fillna(0.0)
    d["shanghai"]["year"] = d["shanghai"]["year"].astype(int)
    if cfg["embedding"] == "file":
        path = os.path.join(inputs, "abstract_vectors.tsv")
        if not os.path.exists(path):
            raise SystemExit(f"missing input: {path} (embedding = file)")
        v = pd.read_csv(path, sep="\t")
        d["vectors"] = {str(r[0]): np.asarray(r[1:], float) for r in v.itertuples(index=False)}
    return d


# ---------------------------------------------------------------- step 1: flags
def flag_ai(works, terms, how):
    text = (works["title"].fillna("") + " " + works["abstract"].fillna("")).str.lower()
    if how == "word":
        pat = r"(?<![a-z0-9])(?:" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")(?![a-z0-9])"
    else:
        pat = "|".join(re.escape(t) for t in terms)
    return text.str.contains(pat, regex=True)


def hpc_label(answer, patterns, unclear):
    a = (answer or "").strip().lower()
    yes = any(re.search(p, a) for lab, p in patterns if lab == "Yes")
    no = any(re.search(p, a) for lab, p in patterns if lab == "No")
    if yes and not no:
        return 1
    if no:
        return 0
    return unclear


class Records:
    """Indexes built once from the records."""

    def __init__(self, d, cfg, terms, hpc_patterns):
        self.cfg = cfg
        w = d["works"].copy()
        w = w[w["publication_year"] <= cfg["snapshot_year"]]
        w["is_ai"] = flag_ai(w, terms, cfg["keyword_match"])
        w["is_cs"] = w["journal_field"] == cfg["cs_field"]
        w = w.sort_values(["publication_date", "work_id"])
        self.works = w.set_index("work_id")
        a = d["authorships"]
        a = a[a["work_id"].isin(self.works.index)]
        self.auth = a
        self.work_authors = a.groupby("work_id")["author_id"].apply(lambda s: sorted(set(s))).to_dict()
        wy = self.works["publication_year"]
        aa = a[["work_id", "author_id"]].drop_duplicates().copy()
        aa["year"] = aa["work_id"].map(wy)
        aa["date"] = aa["work_id"].map(self.works["publication_date"])
        aa["is_ai"] = aa["work_id"].map(self.works["is_ai"])
        aa["is_cs"] = aa["work_id"].map(self.works["is_cs"])
        aa["field"] = aa["work_id"].map(self.works["journal_field"])
        aa = aa.sort_values(["author_id", "date", "work_id"])
        self.papers = {k: g for k, g in aa.groupby("author_id")}
        inwin = aa[aa["year"] <= cfg["data_end"]]
        g = inwin.groupby("author_id")
        self.first_year = g["year"].min().to_dict()
        self.first_field = g["field"].first().to_dict()
        self.first_cs_year = inwin[inwin["is_cs"]].groupby("author_id")["year"].min().to_dict()
        self.first_ai_year = inwin[inwin["is_ai"]].groupby("author_id")["year"].min().to_dict()
        until = cfg["data_end"] if cfg["never_ai_until"] == "data_end" else cfg["snapshot_year"]
        self.ever_ai = set(aa[(aa["year"] <= until) & aa["is_ai"]]["author_id"])
        self.ever_cs = set(inwin[inwin["is_cs"]]["author_id"])
        self.cohort = defaultdict(list)
        for au in sorted(self.first_year):
            self.cohort[(self.first_year[au], self.first_field[au])].append(au)
        # institutions
        inst_w = a[a["institution_id"] != ""][["work_id", "institution_id"]].drop_duplicates().copy()
        inst_w["year"] = inst_w["work_id"].map(wy)
        inst_w["is_ai"] = inst_w["work_id"].map(self.works["is_ai"])
        off = cfg["cites_year_offset"]
        cpy = self.works["cited_by_count"] / (cfg["snapshot_year"] - self.works["publication_year"] + off).clip(lower=1)
        self.cites_per_year = cpy.to_dict()
        inst_w["cpy"] = inst_w["work_id"].map(cpy)
        self.inst_cit = inst_w.groupby("institution_id")["cpy"].mean().to_dict()
        self.ai_spec = self._ai_spec(inst_w)
        sh = d["shanghai"]
        self.shanghai = set(zip(sh["institution_id"], sh["year"]))
        city = dict(zip(d["institutions"]["institution_id"], d["institutions"]["city"]))
        ans = dict(zip(d["hpc_answers"]["city"], d["hpc_answers"]["answer"]))
        self.hpc = {i: (hpc_label(ans[c], hpc_patterns, cfg["hpc_unclear"]) if c in ans else None)
                    for i, c in city.items()}
        # the scientist's own affiliation on each paper (her own authorship rows, not her co-authors')
        self.work_inst = a[a["institution_id"] != ""].groupby(["work_id", "author_id"])["institution_id"].apply(list).to_dict()
        self.work_countries = a[a["country_code"] != ""].groupby("work_id")["country_code"].apply(lambda s: len(set(s))).to_dict()
        # concepts (level 1)
        c = d["work_concepts"]
        c = c[(c["level"].astype(str) == "1") & c["work_id"].isin(self.works.index)]
        self.work_concepts = c.groupby("work_id")["concept"].apply(lambda s: sorted(set(s))).to_dict()
        self._common_cache = {}
        self.vectors = d.get("vectors")
        if cfg["embedding"] == "word2vec":
            self.vectors = word2vec_vectors(self.works, cfg)

    def _ai_spec(self, inst_w):
        top = {}
        for y, g in inst_w.groupby("year"):
            share = g.groupby("institution_id")["is_ai"].mean()
            share = share[share > 0].sort_index()
            k = math.ceil(self.cfg["ai_spec_top_share"] * g["institution_id"].nunique())
            ranked = share.sort_values(ascending=False, kind="mergesort")
            top[y] = set(ranked.index[:k])
        return top

    def commonness_with_ai(self, year):
        """Lee, Walsh and Wang (2015): N_ij * N / (N_i * N_j), over pairs of level-1 concepts within papers of `year`."""
        if year in self._common_cache:
            return self._common_cache[year]
        ai = self.cfg["ai_concept"]
        nij, ni, n = Counter(), Counter(), 0
        ids = self.works.index[self.works["publication_year"] == year]
        for wid in ids:
            cs = self.work_concepts.get(wid, [])
            for x, y in itertools.combinations(cs, 2):
                n += 1
                ni[x] += 1
                ni[y] += 1
                nij[frozenset((x, y))] += 1
        out = {}
        for c in ni:
            if c != ai and ni[ai]:
                out[c] = nij[frozenset((c, ai))] * n / (ni[c] * ni[ai])
        self._common_cache[year] = out
        return out

    # ------------------------------------------------------------ step 3: variables of one scientist at year t
    def sthc(self, author, t):
        cfg = self.cfg
        p = self.papers[author]
        prior = p[p["year"] <= t - 1]
        r = {}
        # institution
        inst = None
        if cfg["affiliation_rule"] == "latest_year_before_t":
            pool = prior
        else:
            pool = p[p["year"] == t]
        for y in sorted(pool["year"].unique(), reverse=True):
            insts = [i for w in pool[pool["year"] == y]["work_id"] for i in self.work_inst.get((w, author), [])]
            if insts:
                cnt = Counter(insts)
                top = max(cnt.values())
                inst = sorted(i for i, k in cnt.items() if k == top)[0]
                break
        iy = t - cfg["inst_year_lag"]
        r["institution_id"] = inst
        r["ai_inst_spe"] = None if inst is None else int(inst in self.ai_spec.get(iy, set()))
        r["inst_cit"] = None if inst is None else self.inst_cit.get(inst)
        r["shanghai"] = None if inst is None else int((inst, iy) in self.shanghai)
        r["hpc"] = None if inst is None else self.hpc.get(inst)
        # social capital: prior co-authors, classified on their own papers up to t - 1
        co, newbie = set(), set()
        for w, y in zip(prior["work_id"], prior["year"]):
            for b in self.work_authors.get(w, []):
                if b == author:
                    continue
                co.add(b)
                if self.first_year.get(b) == y:
                    newbie.add(b)
        cs = {b for b in co if self.first_cs_year.get(b, 9999) <= t - 1}
        ai = {b for b in co if self.first_ai_year.get(b, 9999) <= t - 1}
        r["n_domain_col"] = len(co - cs - ai)
        r["n_cs_col"] = len(cs)
        r["n_ai_col"] = len(ai)
        r["n_newbie_col"] = len(newbie)
        # individual human capital
        r["exploratory"] = exploratory([self.vectors.get(w) for w in prior["work_id"]] if self.vectors else [])
        off = cfg["cites_year_offset"]
        r["cit_stock"] = float(sum(self.cites_per_year[w] * max(t - 1 - y + off, 0)
                                   for w, y in zip(prior["work_id"], prior["year"])))
        r["intl_share"] = float(np.mean([self.work_countries.get(w, 0) >= 2 for w in prior["work_id"]])) if len(prior) else None
        concepts = {c for w in prior["work_id"] for c in self.work_concepts.get(w, []) if c != cfg["ai_concept"]}
        if concepts:
            com = self.commonness_with_ai(t)
            r["proximity"] = max(com.get(c, 0.0) for c in concepts)
        else:
            r["proximity"] = None
        r["n_prior"] = len(prior)
        return r


def exploratory(vecs):
    """Average over all pairs of prior papers of the cosine distance (1 - cosine similarity) of their abstract vectors."""
    v = [x for x in vecs if x is not None and np.linalg.norm(x) > 0]
    if len(v) < 2:
        return None
    m = np.vstack(v)
    m = m / np.linalg.norm(m, axis=1, keepdims=True)
    sim = m @ m.T
    iu = np.triu_indices(len(v), 1)
    return float(np.mean(1.0 - sim[iu]))


def word2vec_vectors(works, cfg):
    """Free, local Word2Vec (gensim). No paid model, no key. Abstract vector = mean of its word vectors."""
    from gensim.models import Word2Vec
    toks = {w: re.findall(r"[a-z0-9]+", (a or "").lower()) for w, a in works["abstract"].items()}
    k = cfg["word2vec"]
    model = Word2Vec(sentences=[t for t in toks.values() if t], vector_size=k["vector_size"], window=k["window"],
                     min_count=k["min_count"], sg=k["sg"], epochs=k["epochs"], seed=k["seed"], workers=k["workers"])
    out = {}
    for w, t in toks.items():
        t = [x for x in t if x in model.wv]
        if t:
            out[w] = np.mean([model.wv[x] for x in t], axis=0)
    return out


# ---------------------------------------------------------------- step 2: focal scientists and candidates
def focal_scientists(R):
    cfg = R.cfg
    out = []
    for a, fy in R.first_year.items():
        if a in R.ever_cs:
            continue
        if not (fy > cfg["first_year_after"] if cfg["first_year_strict"] else fy >= cfg["first_year_after"]):
            continue
        t = R.first_ai_year.get(a)
        if t is None or not (cfg["ai_first_year_min"] <= t <= cfg["ai_first_year_max"]):
            continue
        p = R.papers[a]
        if (p["year"] < t).sum() < cfg["min_prior_papers"]:
            continue
        if not ((p["year"] > t) & (p["year"] <= cfg["data_end"])).any():
            continue
        first_ai = p[(p["year"] == t) & p["is_ai"]].iloc[0]
        out.append({"author_id": a, "t": t, "first_year": fy, "first_field": R.first_field[a],
                    "ai_field": first_ai["field"]})
    return pd.DataFrame(out, columns=["author_id", "t", "first_year", "first_field", "ai_field"])


def eligible_controls(R, f):
    """Non-users that satisfy the three conditions of page 22 for focal row f."""
    cfg = R.cfg
    out = []
    for b in R.cohort.get((f["first_year"], f["first_field"]), []):
        if b in R.ever_ai or b in R.ever_cs or b == f["author_id"]:
            continue
        p = R.papers[b]
        t = f["t"]
        if not ((p["year"] == t) & (~p["is_ai"]) & (p["field"] == f["ai_field"])).any():
            continue
        if not ((p["year"] > t) & (p["year"] <= cfg["data_end"])).any():
            continue
        if (p["year"] < t).sum() < cfg["min_prior_papers_control"]:
            continue
        out.append(b)
    return sorted(out)


def complete(r):
    return all(r.get(v) is not None and not (isinstance(r[v], float) and math.isnan(r[v])) for v in ALL_VARS)


def build_pairs(R):
    cfg = R.cfg
    foc = focal_scientists(R)
    cache = {}

    def var(a, t):
        if (a, t) not in cache:
            cache[(a, t)] = R.sthc(a, t)
        return cache[(a, t)]

    rows = foc.to_dict("records")
    if cfg["drop_incomplete"] == "before_matching":
        rows = [f for f in rows if complete(var(f["author_id"], f["t"]))]
    rng = np.random.default_rng(cfg["match_seed"])
    order = list(range(len(rows)))
    if cfg["match_pick"] == "random":
        rng.shuffle(order)
    used, pairs = set(), []
    for k in order:
        f = rows[k]
        cands = eligible_controls(R, f)
        if cfg["drop_incomplete"] == "before_matching":
            cands = [b for b in cands if complete(var(b, f["t"]))]
        if not cfg["match_replacement"]:
            cands = [b for b in cands if b not in used]
        if not cands:
            continue
        b = cands[int(rng.integers(len(cands)))] if cfg["match_pick"] == "random" else cands[0]
        if not complete(var(b, f["t"])):
            continue
        used.add(b)
        pid = len(pairs) + 1
        for a, y in ((f["author_id"], 1), (b, 0)):
            r = dict(var(a, f["t"]))
            r.update({"pair_id": pid, "author_id": a, "y": y, "t": f["t"], "first_year": f["first_year"],
                      "first_field": f["first_field"], "ai_field": f["ai_field"]})
            pairs.append(r)
    cols = ["pair_id", "author_id", "y", "t", "first_year", "first_field", "ai_field", "institution_id", "n_prior"] + ALL_VARS
    return foc, pd.DataFrame(pairs, columns=cols)


def transform(pairs, cfg):
    x = pairs.copy()
    for v in cfg["log_vars"]:
        x[v] = np.log1p(x[v].astype(float)) if cfg["log_form"] == "log1p" else np.log(x[v].astype(float))
    if cfg["standardize_exploratory"]:
        x["exploratory"] = (x["exploratory"] - x["exploratory"].mean()) / x["exploratory"].std()
    return x


# ---------------------------------------------------------------- step 5: conditional logit on pairs
def clogit(x, cols, cfg):
    from statsmodels.discrete.conditional_models import ConditionalLogit
    X = x[cols].astype(float).to_numpy()
    res = ConditionalLogit(x["y"].to_numpy(), X, groups=x["pair_id"].to_numpy()).fit(disp=0, method="bfgs", maxiter=500)
    res = ConditionalLogit(x["y"].to_numpy(), X, groups=x["pair_id"].to_numpy()).fit(
        disp=0, method="newton", start_params=res.params, maxiter=100)
    b, se = np.asarray(res.params), np.asarray(res.bse)
    n_pairs = x["pair_id"].nunique()
    ll = float(res.llf)
    shown = b if cfg["report_scale"] == "coefficient" else np.exp(b)
    return {"coef": dict(zip(cols, shown)), "se": dict(zip(cols, se)), "odds_ratio": dict(zip(cols, np.exp(b))),
            "nobs": len(x), "loglik": ll, "lr": 2 * (ll - n_pairs * math.log(0.5))}


def pair_logit(x, cols):
    """Second, independent estimator: with one adopter per pair the conditional likelihood is a logit without
    constant on the within-pair difference (focal minus matched). Newton steps in numpy."""
    x = x.sort_values(["pair_id", "y"])
    f = x[x["y"] == 1].set_index("pair_id")[cols].astype(float)
    c = x[x["y"] == 0].set_index("pair_id")[cols].astype(float)
    d = (f - c.loc[f.index]).to_numpy()
    b = np.zeros(d.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-d @ b))
        g = d.T @ (1 - p)
        h = (d * (p * (1 - p))[:, None]).T @ d
        step = np.linalg.solve(h, g)
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    p = 1 / (1 + np.exp(-d @ b))
    h = (d * (p * (1 - p))[:, None]).T @ d
    return b, np.sqrt(np.diag(np.linalg.inv(h)))
