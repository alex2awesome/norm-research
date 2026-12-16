#!/usr/bin/env python3
"""Patents, examiner outcome (task patent_outcome): the per-application prosecution record of Cohort A, read on sk3 and written to
STDOUT (base64 of a gzip CSV). Nothing is written on sk3. This is the code that produced cohortA_prosecution_meta.csv.gz on
2026-11-15 (md5 57036be62630dfbfb969b28fa073cc77, 579,084 rows in Cohort A row order); it was run read-only from the laptop:

  ssh sk3 '<ai_usage env>/bin/python - <<"EOF" ... EOF' < /dev/null > cohortA_meta.b64      (the body below, as a heredoc)
  python3 -c "import base64; open('cohortA_prosecution_meta.csv.gz','wb').write(base64.b64decode(open('cohortA_meta.b64').read()))"

Sources (sk3, datasets/patents/):
  patents_final_outcome_cpc_balanced_with_rejections.csv.gz   Cohort A (579,084 rows; byte size 549,748,338, identical to the laptop copy);
                                                              only pgpub_id, app_id, judgement are read (never the rejected_* columns)
  raw/patentsview_pg/pg_published_application.tsv.zip         PatentsView pre-grant publications: filing_date (pv_filing_date),
                                                              published_date, wipo_kind, application_title
  processed/prosecution_event_panel.parquet                   scripts/patents_event_panel.py (PatEx transactions, deduped):
                                                              filing_date (px_filing_date), final_outcome, n_oa_rounds, first_ctnf,
                                                              first_ctfr, first_allow, first_abn, noa_before_abandon
Join keys: pgpub_id (PatentsView) and the zero-stripped application number (panel). Columns of the output, in order:
  judgement, pgpub_id, app_id, application_id, pv_filing_date, published_date, wipo_kind, application_title, px_filing_date,
  final_outcome, n_oa_rounds, first_ctnf, first_ctfr, first_allow, first_abn, noa_before_abandon
The prosecution dates are used by build_patent_outcome_inputs.py ONLY to select applications (text published before the first
examiner action; label agreement; allowance before abandonment); they never enter a text, a feature or a prompt.
"""
import sys, io, zipfile, gzip, base64
import pandas as pd
P = "/lfs/skampere3/0/alexspan/norm-research/datasets/patents"
pr = lambda *a: print(*a, file=sys.stderr, flush=True)
A = pd.read_csv(P + "/patents_final_outcome_cpc_balanced_with_rejections.csv.gz", usecols=["pgpub_id", "app_id", "judgement"], dtype=str)
pr("cohortA", len(A), A.pgpub_id.nunique(), A.app_id.nunique(), A.head(3).to_dict("records"))
ids = set(A.pgpub_id)
with zipfile.ZipFile(P + "/raw/patentsview_pg/pg_published_application.tsv.zip") as z:
    with z.open(z.namelist()[0]) as fh:
        G = pd.read_csv(fh, sep="\t", dtype=str, usecols=["pgpub_id", "application_id", "filing_date", "published_date", "wipo_kind", "application_title"])
pr("pg_published_application", len(G))
G = G[G.pgpub_id.isin(ids)].drop_duplicates("pgpub_id")
pr("pg matched", len(G), "of", len(ids))
Pn = pd.read_parquet(P + "/processed/prosecution_event_panel.parquet", columns=["application_number", "filing_date", "final_outcome", "n_oa_rounds", "first_ctnf", "first_ctfr", "first_allow", "first_abn", "noa_before_abandon"])
apps = set(A.app_id)
strip = lambda s: s.lstrip("0")
Pn["k"] = Pn.application_number.astype(str).map(strip)
A["k"] = A.app_id.astype(str).map(strip)
Pn = Pn[Pn.k.isin(set(A.k))].drop_duplicates("k")
pr("panel matched", len(Pn), "of", A.k.nunique())
M = A.merge(G.rename(columns={"filing_date": "pv_filing_date"}), on="pgpub_id", how="left").merge(Pn.drop(columns=["application_number"]).rename(columns={"filing_date": "px_filing_date"}), on="k", how="left")
for c in ["first_ctnf", "first_ctfr", "first_allow", "first_abn", "px_filing_date"]:
    M[c] = pd.to_datetime(M[c], errors="coerce").dt.strftime("%Y-%m-%d")
M = M.drop(columns=["k"])
pr("merged", len(M), list(M.columns))
pr(M.head(3).to_dict("records"))
buf = io.BytesIO()
with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:
    g.write(M.to_csv(index=False).encode())
sys.stdout.write(base64.b64encode(buf.getvalue()).decode())
pr("PULL_DONE bytes", len(buf.getvalue()))
