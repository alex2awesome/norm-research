#!/usr/bin/env python3
"""Patents, examiner outcome (Law & policy, task patent_outcome): population, judge population and dense inputs, built from
Cohort A of the paper (datasets/patents/patents_final_outcome_cpc_balanced_with_rejections.csv.gz, 579,084 rows) and the
per-application prosecution record pulled read-only from sk3 (../cohortA_prosecution_meta.csv.gz, ../pull_cohortA_meta.py).

Construct. Scored text = claim 1 of the PUBLISHED pre-grant application (PatentsView pg_claims, as Cohort A stores it), i.e. the
first independent claim as the applicant filed it, kept only where that text provably predates every examiner action on the
application. Label = the later examiner outcome of the application: 1 = granted, 0 = abandoned (Cohort A's `judgement`).
This is NOT the withdrawn claim-level row (paper: "Patent application granted", 59,937 claim rows): that row's label was the
claim-level rejection, its text carried eight retrieved prior-art passages with the examiner's cited reference appended for
positives only (99.66% of positives, 0% of negatives), and the claim's printed position ("of claim N") alone scored .75.
Here no reference, no examiner citation, no rejection flag (Cohort A's rejected_* columns are never read) and no claim
number enters any text.

Selection (counts printed and stored in the stats file), in order:
  1. Cohort A rows; one row per pgpub_id (1,654 repeated rows of the same application are dropped; their texts are identical)
  2. label agrees with the prosecution panel (granted <-> 1, abandoned <-> 0; 1,002 "abandoned" rows the panel lists as
     pending, i.e. revived, are dropped)
  3. no allowance before abandonment (noa_before_abandon: the examiner allowed, the applicant walked; 6,313 rows)
  4. text as filed: has_prelim_amend == 0 AND no claim-status marker anywhere in the claims ("(canceled)", "(original)",
     "(currently amended)", "(previously presented)", "(new)", "(withdrawn)", ...): drops preliminary-amendment claim listings
  5. published before the first examiner action: published_date < min(first non-final rejection, first final rejection, first
     allowance), all three dates present-or-absent as recorded; rows with no examiner event at all are dropped (unverifiable)
  6. filed directly in the US: PatentsView filing_date == PatEx filing_date. The two differ for national-stage (PCT) entries
     (PatentsView keeps the international filing date, median 553 days earlier), whose claims may already have been amended
     in response to an International Searching Authority report, i.e. after an examiner action
  7. claim 1 parsed (the first claim block starts with "1" and a separator), independent (no "claim N" reference), and at
     least MIN_CHARS characters after normalization
  8. exact duplicate claim texts (after normalization): cross-label duplicates dropped entirely, same-label duplicates kept once
Balance: strata = (CPC section, filing year (PatEx filing date)); N_PER_LABEL positives and as many negatives are allocated to the
strata in proportion to min(pos, neg) of each stratum (largest remainder), so every stratum is exactly 50/50 and neither class nor
year alone predicts the label in the population; within a (stratum, label) rows are taken in sha256("patent_outcome-sample|" + app_id)
order. Groups: applications whose normalized abstracts are identical (continuations and divisionals carry the parent's
abstract) form one group (union-find); split = sha256("patent_outcome-split|" + group) % 1000: < 800 train, < 900 eval, else
test. Known limits: continuation status is not available (no PatEx continuity table on the box), so an application abandoned
in favour of a continuation is a 0; restriction requirements are not in the panel, so step 5 checks rejections and allowances.

Normalization (norm): one rule for human claims and for generated claims (t2_patents.body reads this function by name): runs of
white space (newlines, tabs, em-spaces included) become one space; the spaces PatentsView inserts at tag boundaries before
, ; : ) ] and after ( [, and before a sentence-final period, are removed ("( 10 )" -> "(10)", "claim 1 ," -> "claim 1,"). The
spaces PatentsView puts around sub- and superscripts ("CH 2", "cm 3") cannot be told from real spaces and are kept.

Writes (never overwrites a file whose content differs; an identical file is left as it is):
  va/patent_outcome_population.csv.gz      id (= app_id), app_id, pgpub_id, group, split, label, cpc_section, filing_year,
                                           pub_year, title, abstract, claim: every row (train, eval, test); the judge scores the
                                           eval + test rows (score_patent_outcome_bank.JUDGE_SPLITS)
  va/patent_outcome_population_stats.json  counts, the class-only / year-only / length-only AUCs, a CPU text baseline
  dense_standard/data.csv                  id, text, judgement, group: every row; text = dense_text(claim) =
                                           "CLAIM ELEMENT:\\n" + claim (the text-only dense layout of the claim-only rebuild, datasets/patents/v3_claimonly)
  dense_standard/split/{train,eval,test}.csv

  python3 build_patent_outcome_inputs.py [--check]     (--check: build in memory and compare with the files on disk; writes nothing)
"""
from __future__ import annotations

import argparse, ast, csv, gzip, hashlib, io, json, re, sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                 # datasets/patents/patent_outcome/va
PO = HERE.parent                                       # datasets/patents/patent_outcome
PAT = PO.parent                                        # datasets/patents
REPO = PAT.parents[1]
COHORT_A = PAT / "patents_final_outcome_cpc_balanced_with_rejections.csv.gz"
COHORT_A_BUILDER = PAT / "build_final_outcome_with_rejections.py"           # write_output's text statement (layout check)
COHORT_A_BYTES = 549748338
META = PO / "cohortA_prosecution_meta.csv.gz"
META_MD5 = "57036be62630dfbfb969b28fa073cc77"
POP = HERE / "patent_outcome_population.csv.gz"
STATS = HERE / "patent_outcome_population_stats.json"
DENSE = PO / "dense_standard"
SPLITS = ("train", "eval", "test")
N_PER_LABEL = 30000
MIN_CHARS = 40
DENSE_HEAD = "CLAIM ELEMENT:\n"                        # the claim-only rebuild's text-only dense rendering ("CLAIM ELEMENT:\n" + element)
csv.field_size_limit(2 ** 31 - 1)

CLAIM_SPLIT = re.compile(r"\n\n(?=\d+\s*[-.):]\s)")                   # PatentsView pg_claims: blank line + "<n> . "
NUM1 = re.compile(r"\A\s*1\s*[-.):]\s*")
STATUS = re.compile(r"\(\s*(?:canceled|cancelled|original|currently amended|previously presented|previously amended|presently amended|"
                    r"new|withdrawn|amended|not entered)\s*\)", re.I)
DEP_REF = re.compile(r"\bclaims?\s+\d", re.I)
WS = re.compile(r"\s+")


def norm(s):
    """one storage rule for human and generated claims (and the abstracts shown to the generator)"""
    s = WS.sub(" ", s or "")
    s = re.sub(r" ([,;:)\]])", r"\1", s)
    s = re.sub(r" \.(?= |$)", ".", s)
    s = re.sub(r"([(\[]) ", r"\1", s)
    return s.strip()


def dense_text(claim):
    return DENSE_HEAD + claim


def claim1_of(claims):
    """claim 1 of a PatentsView claims block (number stripped), or None when the first block is not claim 1"""
    first = CLAIM_SPLIT.split(claims, 1)[0]
    m = NUM1.match(first)
    return first[m.end():] if m else None


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def text_stmt():
    """build_final_outcome_with_rejections.write_output's own statement text = f"ABSTRACT:...CLAIMS:..." (compiled)"""
    src = COHORT_A_BUILDER.read_text(); tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "write_output")
    node = next(n for n in ast.walk(fn) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "text" for t in n.targets))
    return compile(ast.Module([node], []), str(COHORT_A_BUILDER), "exec")


def read_cohort_a():
    assert COHORT_A.stat().st_size == COHORT_A_BYTES, f"{COHORT_A}: size differs from the frozen Cohort A"
    st = text_stmt(); rows = []; bad = 0
    with gzip.open(COHORT_A, "rt", newline="") as f:
        for r in csv.DictReader(f):
            t = r["text"]; i = t.find("\n\nCLAIMS:\n")
            ab, cl = t[len("ABSTRACT:\n"):i], t[i + len("\n\nCLAIMS:\n"):]
            ns = dict(abstract=ab, claims=cl); exec(st, ns); bad += ns["text"] != t or not t.startswith("ABSTRACT:\n")
            rows.append(dict(pgpub_id=r["pgpub_id"], app_id=r["app_id"], y=int(r["judgement"]), cpc=r["cpc_section"], pub_year=int(r["year"]),
                             prelim=int(r["has_prelim_amend"]), status_any=bool(STATUS.search(cl)), claim1=claim1_of(cl), abstract=ab))
    print(f"[cohort A] {len(rows)} rows; write_output's text statement re-renders {len(rows) - bad} of {len(rows)}", flush=True)
    assert bad == 0
    return pd.DataFrame(rows)


def read_meta(A):
    assert hashlib.md5(META.read_bytes()).hexdigest() == META_MD5, f"{META}: md5 differs from the pulled file"
    M = pd.read_csv(META, dtype=str, keep_default_na=False)
    assert len(M) == len(A) and (M.pgpub_id.values == A.pgpub_id.values).all() and (M.app_id.values == A.app_id.values).all() \
        and (M.judgement.values == A.y.astype(str).values).all(), "prosecution record is not row-aligned with Cohort A"
    return M


def rank_auc(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]; n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def select(A, M):
    D = pd.concat([A, M.drop(columns=["pgpub_id", "app_id", "judgement"])], axis=1)
    dt = lambda c: pd.to_datetime(D[c], errors="coerce")
    pub, first_exam = dt("published_date"), pd.concat([dt("first_ctnf"), dt("first_ctfr"), dt("first_allow")], axis=1).min(axis=1)
    D["claim"] = D.claim1.map(lambda s: norm(s) if s is not None else "")
    steps = OrderedDict(); keep = pd.Series(True, index=D.index); steps["Cohort A rows"] = int(keep.sum())

    def step(name, m):
        nonlocal keep
        keep &= m; steps[name] = int(keep.sum())
    step("1 one row per pgpub_id", ~D.pgpub_id.duplicated(keep="first"))
    step("2 label agrees with the prosecution panel", ((D.y == 1) & (D.final_outcome == "granted")) | ((D.y == 0) & (D.final_outcome == "abandoned")))
    step("3 no allowance before abandonment", D.noa_before_abandon != "True")
    step("4 text as filed (no preliminary-amendment or claim-status marker)", (D.prelim == 0) & ~D.status_any)
    step("5 published before the first examiner action", first_exam.notna() & (pub < first_exam))
    step("6 filed directly in the US (PatentsView filing date == PatEx filing date)", (D.pv_filing_date == D.px_filing_date) & (D.px_filing_date != ""))
    step("7 claim 1 parsed, independent, >= MIN_CHARS", D.claim1.notna() & (D.claim.str.len() >= MIN_CHARS) & ~D.claim.map(lambda s: bool(DEP_REF.search(s))))
    K = D[keep].copy()
    K["filing_year"] = pd.to_datetime(K.px_filing_date).dt.year.astype(int)
    K["chash"] = K.claim.map(sha)
    nl = K.groupby("chash").y.transform("nunique"); K = K[nl == 1]
    K["skey"] = ("patent_outcome-sample|" + K.app_id).map(sha)
    K = K.sort_values("skey").drop_duplicates("chash", keep="first")
    steps["8 exact duplicate claim texts: cross-label dropped, same-label kept once"] = int(len(K))
    return K, steps


def balance(K):
    cells = K.groupby(["cpc", "filing_year", "y"]).size().unstack(fill_value=0)
    m = cells.min(axis=1); m = m[m > 0]
    quota = m / m.sum() * N_PER_LABEL; k = np.floor(quota).astype(int)
    rem = (quota - k).sort_values(ascending=False, kind="mergesort")
    for c in rem.index[: N_PER_LABEL - int(k.sum())]:
        k[c] += 1
    assert int(k.sum()) == N_PER_LABEL and (k <= m).all()
    parts = []
    for (cpc, fy), n in k.items():
        for lab in (0, 1):
            g = K[(K.cpc == cpc) & (K.filing_year == fy) & (K.y == lab)].sort_values("skey")
            parts.append(g.head(int(n)))
    S = pd.concat(parts)
    return S, dict(cells=int(len(k)), cells_dropped_one_class=int((cells.min(axis=1) == 0).sum()),
                   per_cell=k.rename("per_label").reset_index().to_dict("records"))


def groups_and_split(S):
    parent = {a: a for a in S.app_id}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    first = {}
    for a, ab in zip(S.app_id, S.abstract.map(lambda s: sha(norm(s).lower()))):
        if ab in first:
            ra, rb = find(a), find(first[ab])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        else:
            first[ab] = a
    S = S.copy(); S["group"] = S.app_id.map(find)
    b = S.group.map(lambda g: int(sha("patent_outcome-split|" + g), 16) % 1000)
    S["split"] = np.where(b < 800, "train", np.where(b < 900, "eval", "test"))
    return S


def text_baseline(S):
    """CPU leak screen: hashing TF-IDF (1-2 grams) + logistic regression on the claim, train -> eval + test"""
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    from sklearn.linear_model import LogisticRegression
    hv = HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 20, alternate_sign=False, norm=None); tf = TfidfTransformer(sublinear_tf=True)
    tr, ho = S[S.split == "train"], S[S.split != "train"]
    Xtr = tf.fit_transform(hv.transform(tr.claim)); Xho = tf.transform(hv.transform(ho.claim))
    out = {}
    for C in (0.25, 1.0, 4.0):
        lr = LogisticRegression(C=C, max_iter=2000).fit(Xtr, tr.y)
        out[f"C={C}"] = round(rank_auc(ho.y, lr.decision_function(Xho)), 4)
    return out


def leak_aucs(S):
    """class-only, year-only and length-only AUCs: in the population (in-sample rate of the stratum) and held-out (rate learned on
    train, applied to eval + test)"""
    tr, ho = S[S.split == "train"], S[S.split != "train"]; out = {}
    for nm, col in (("cpc_section", "cpc"), ("filing_year", "filing_year"), ("pub_year", "pub_year"), ("cpc_x_filing_year", None)):
        key = (lambda d: d.cpc + "|" + d.filing_year.astype(str)) if col is None else (lambda d, c=col: d[c].astype(str))
        rate_all = S.groupby(key(S)).y.mean(); rate_tr = tr.groupby(key(tr)).y.mean()
        out[nm] = dict(population_in_sample=round(rank_auc(S.y, key(S).map(rate_all)), 4),
                       heldout_from_train_rates=round(rank_auc(ho.y, key(ho).map(rate_tr).fillna(.5)), 4))
    out["claim_chars"] = dict(population=round(rank_auc(S.y, S.claim.str.len()), 4), heldout=round(rank_auc(ho.y, ho.claim.str.len()), 4))
    out["claim_words"] = dict(population=round(rank_auc(S.y, S.claim.str.split().str.len()), 4))
    out["abstract_chars (prompt, not scored)"] = dict(population=round(rank_auc(S.y, S.abstract.str.len()), 4))
    return out


def csv_bytes(df):
    return df.to_csv(index=False).encode()


def put(path, data, gz=False, check=False):
    if path.exists():
        old = gzip.decompress(path.read_bytes()) if gz else path.read_bytes()
        assert old == data, f"{path} exists with different content: not overwritten (build into a new name)"
        return "identical, kept"
    if check:
        return "missing"
    path.parent.mkdir(parents=True, exist_ok=True)
    if gz:
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as z:
            z.write(data)
        data = buf.getvalue()
    path.write_bytes(data)
    return "written"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    A = read_cohort_a(); M = read_meta(A)
    K, steps = select(A, M)
    for k, v in steps.items():
        print(f"  {v:>8,}  {k}")
    S, bal = balance(K)
    S = groups_and_split(S)
    S["title"] = S.application_title.str.strip(); S["abstract"] = S.abstract.map(norm)
    S["order"] = ("patent_outcome-order|" + S.app_id).map(sha); S = S.sort_values("order").reset_index(drop=True)
    assert S.app_id.is_unique and (S.claim.map(norm) == S.claim).all() and (S.groupby("group").split.nunique() == 1).all()
    assert (S.title != "").all() and (S.abstract != "").all()
    pop = pd.DataFrame(dict(id=S.app_id, app_id=S.app_id, pgpub_id=S.pgpub_id, group=S.group, split=S.split, label=S.y.astype(int),
                            cpc_section=S.cpc, filing_year=S.filing_year, pub_year=S.pub_year, title=S.title, abstract=S.abstract, claim=S.claim))
    data = pd.DataFrame(dict(id=pop.id, text=pop.claim.map(dense_text), judgement=pop.label, group=pop.group))
    sp = {s: data[pop.split.values == s] for s in SPLITS}
    c = lambda x, y="label", g="group": dict(rows=int(len(x)), pos=int((x[y] == 1).sum()), groups=int(x[g].nunique()))
    held = pop[pop.split.isin(["eval", "test"])]
    gs = pop.groupby("group").size()
    L = pop.claim.str.len()
    stats = dict(
        source=dict(cohort_a=str(COHORT_A.relative_to(REPO)), cohort_a_bytes=COHORT_A_BYTES, prosecution_record=str(META.relative_to(REPO)), md5=META_MD5),
        selection=steps, balance=dict(n_per_label=N_PER_LABEL, cells=bal["cells"], cells_dropped_one_class=bal["cells_dropped_one_class"]),
        population=dict(total=c(pop), **{s: c(pop[pop.split == s]) for s in SPLITS}, heldout_judged=c(held),
                        multi_member_groups=int((gs > 1).sum()), rows_in_multi_member_groups=int(gs[gs > 1].sum()),
                        by_cpc=pop.groupby("cpc_section").label.agg(["size", "mean"]).round(4).to_dict("index"),
                        by_filing_year=pop.groupby("filing_year").label.agg(["size", "mean"]).round(4).to_dict("index")),
        dense=dict(data=c(data, "judgement", "group"), **{s: c(sp[s], "judgement", "group") for s in SPLITS},
                   fractions={s: round(len(sp[s]) / len(data), 4) for s in SPLITS}, text="dense_text(claim) = 'CLAIM ELEMENT:\\n' + claim"),
        claim_chars=dict(median=int(L.median()), p95=int(L.quantile(.95)), p99=int(L.quantile(.99)), max=int(L.max()),
                         over_5000_judge_middle_omitted=int((L > 5000).sum()), over_4000_approx_over_1000_tokens=int((L > 4000).sum()),
                         ends_with_period=round(float(pop.claim.str.endswith(".").mean()), 4)),
        leak_screen=dict(alone_auc=leak_aucs(S), tfidf_claim_baseline_heldout_auc=text_baseline(S)))
    print(json.dumps(stats["population"]["total"]), json.dumps(stats["dense"]["fractions"]))
    print(json.dumps(stats["leak_screen"], indent=1)); print(json.dumps(stats["claim_chars"]))
    res = {POP: put(POP, csv_bytes(pop), gz=True, check=a.check),
           STATS: put(STATS, (json.dumps(stats, indent=1) + "\n").encode(), check=a.check),
           DENSE / "data.csv": put(DENSE / "data.csv", csv_bytes(data), check=a.check)}
    for s in SPLITS:
        res[DENSE / "split" / f"{s}.csv"] = put(DENSE / "split" / f"{s}.csv", csv_bytes(sp[s]), check=a.check)
    for k, v in res.items():
        print(f"  {v:16s} {k}")


if __name__ == "__main__":
    main()
