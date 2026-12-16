#!/usr/bin/env python3
"""Code deep V-exec, stage 2 (reduced; run on sk3 CPU): from the collect-stage
population (outputs/vexec/code_deep/population.parquet: row_id, repo, judgement,
diff_abspath, base_sha ...), compute
  dependency existence (EXEC, external): package names added in requirements*.txt,
     pyproject/setup.py, package.json, go.mod -> exists on PyPI / npm (go.mod: module
     path host resolves is NOT checked; go deps counted only). Cached, <=2 req/s.
  bandit on added Python lines (EXEC-adjacent): added lines of each .py hunk are
     written to a temp file and scanned with bandit -f json; findings counted by
     severity (only findings on added code by construction).
No checkouts exist on this box, so patch-applies-to-base is not computed.
Subsample: all PRs touching a dependency file; bandit on up to N_BANDIT PRs with
added Python lines (stratified by repo). Output: outputs/vexec/code_deep/stage2/
  features.parquet, manifest.json, readout.json, log.
"""
import json, os, re, sys, time, subprocess, tempfile, random
from pathlib import Path
import numpy as np, pandas as pd
import urllib.request, urllib.error
R = Path(os.environ.get("NR_REPO", "/lfs/skampere3/0/alexspan/norm-research"))
D = R / "outputs/vexec/code_deep"; OUT = D / "stage2"; OUT.mkdir(exist_ok=True)
N_BANDIT = int(os.environ.get("N_BANDIT", "4000")); BANDIT = os.environ.get("BANDIT_BIN", "bandit")
pop = pd.read_parquet(D / "population.parquet"); print("population", pop.shape, flush=True)
cache_f = OUT / "registry_cache.json"; cache = json.load(open(cache_f)) if cache_f.exists() else {}
last = [0.0]
def exists(kind, name):
    key = f"{kind}:{name}"
    if key in cache: return cache[key]
    url = f"https://pypi.org/pypi/{name}/json" if kind == "pypi" else f"https://registry.npmjs.org/{name}"
    dt = time.time() - last[0]
    if dt < .5: time.sleep(.5 - dt)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "norm-research vexec audit contact@example.org"})
        with urllib.request.urlopen(req, timeout=15) as r: ok = (r.status == 200)
    except urllib.error.HTTPError as e: ok = False if e.code == 404 else None
    except Exception: ok = None
    last[0] = time.time(); cache[key] = ok
    if len(cache) % 50 == 0: json.dump(cache, open(cache_f, "w"))
    return ok
REQ = re.compile(r"^\+\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:[=<>!~;\[]|$)")
PJ = re.compile(r'^\+\s*"(@?[a-z0-9][a-z0-9._/-]*)"\s*:\s*"')
def parse_diff(text):
    """yield (path, added_lines) per file"""
    cur = None; added = []
    for line in text.splitlines():
        if line.startswith("+++ "):
            if cur: yield cur, added
            cur = line[4:].strip(); cur = cur[2:] if cur.startswith("b/") else cur; added = []
        elif line.startswith("+") and not line.startswith("+++"): added.append(line)
    if cur: yield cur, added
rows = []; t0 = time.time(); rng = random.Random(0)
py_candidates = []
for i, r in pop.iterrows():
    try: text = open(r.diff_abspath, errors="ignore").read(2_000_000)
    except Exception: continue
    feats = dict(row_id=r.row_id, repo=r.repo, judgement=int(r.judgement), n_added_deps=0, n_deps_checked=0, n_deps_exist=0, n_deps_missing=0, dep_files_touched=0, has_added_py=0)
    for path, added in parse_diff(text):
        base = os.path.basename(path).lower()
        if base.startswith("requirements") and base.endswith(".txt") or base in ("pyproject.toml", "setup.py", "setup.cfg"):
            feats["dep_files_touched"] += 1
            for l in added:
                m = REQ.match(l)
                if m and not l.strip("+ ").startswith(("#", "-", "[")):
                    name = m.group(1).lower()
                    if name in ("python", "install_requires", "dependencies", "name", "version"): continue
                    feats["n_added_deps"] += 1; ok = exists("pypi", name)
                    if ok is not None: feats["n_deps_checked"] += 1; feats["n_deps_exist"] += int(ok); feats["n_deps_missing"] += int(not ok)
        elif base == "package.json":
            feats["dep_files_touched"] += 1
            for l in added:
                m = PJ.match(l)
                if m and m.group(1) not in ("name", "version", "main", "scripts", "license", "description", "author", "repository", "homepage", "bugs", "keywords", "engines", "types", "module", "type", "files", "private", "browser", "exports", "typings", "publishConfig", "peerDependencies", "devDependencies", "dependencies"):
                    feats["n_added_deps"] += 1; ok = exists("npm", m.group(1))
                    if ok is not None: feats["n_deps_checked"] += 1; feats["n_deps_exist"] += int(ok); feats["n_deps_missing"] += int(not ok)
        elif base == "go.mod":
            feats["dep_files_touched"] += 1; feats["n_added_deps"] += sum(1 for l in added if re.match(r"^\+\s*[a-z0-9.-]+/[^\s]+\s+v", l))
        if path.endswith(".py") and any(l.strip("+ ") for l in added): feats["has_added_py"] = 1
    if feats["has_added_py"]: py_candidates.append((r.row_id, r.repo, r.diff_abspath))
    rows.append(feats)
    if len(rows) % 5000 == 0: print(f"[deps] {len(rows)} rows, {time.time()-t0:.0f}s, cache {len(cache)}", flush=True)
json.dump(cache, open(cache_f, "w"))
df = pd.DataFrame(rows); print("deps done", df.shape, "touch dep files:", int((df.dep_files_touched > 0).sum()), "with added py:", len(py_candidates), flush=True)
# ---- bandit on a repo-stratified subsample of PRs with added python ----
have_bandit = subprocess.run([BANDIT, "--version"], capture_output=True).returncode == 0
by_repo = {}
for rid, repo, p in py_candidates: by_repo.setdefault(repo, []).append((rid, p))
sample = []
while len(sample) < min(N_BANDIT, len(py_candidates)):
    for repo, lst in by_repo.items():
        if lst: sample.append(lst.pop(rng.randrange(len(lst))))
        if len(sample) >= N_BANDIT: break
    if not any(by_repo.values()): break
bres = {}
if have_bandit:
    for k, (rid, p) in enumerate(sample):
        text = open(p, errors="ignore").read(2_000_000); n_hi = n_med = n_lo = 0; n_files = 0
        with tempfile.TemporaryDirectory() as td:
            for j, (path, added) in enumerate(parse_diff(text)):
                if not path.endswith(".py"): continue
                code = "\n".join(l[1:] for l in added)
                if not code.strip(): continue
                open(f"{td}/f{j}.py", "w").write(code); n_files += 1
            if n_files:
                pr = subprocess.run([BANDIT, "-q", "-f", "json", "-r", td], capture_output=True, text=True, timeout=300)
                try:
                    res = json.loads(pr.stdout or "{}").get("results", [])
                    for f in res:
                        sev = f.get("issue_severity", "").upper(); n_hi += sev == "HIGH"; n_med += sev == "MEDIUM"; n_lo += sev == "LOW"
                except Exception: pass
        bres[rid] = dict(bandit_files=n_files, bandit_high=n_hi, bandit_medium=n_med, bandit_low=n_lo, any_high=int(n_hi > 0))
        if (k + 1) % 250 == 0: print(f"[bandit] {k+1}/{len(sample)} {time.time()-t0:.0f}s", flush=True)
else: print("bandit not available; skipping", flush=True)
for c in ("bandit_files", "bandit_high", "bandit_medium", "bandit_low", "any_high"): df[c] = df.row_id.map(lambda r: bres.get(r, {}).get(c))
df.to_parquet(OUT / "features.parquet")
# ---- readout ----
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
def oof(sub, cols):
    X = sub[cols].astype(float).values; y = sub.judgement.values; g = sub.repo.values; p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))
ro = {}
dsub = df[df.n_deps_checked > 0].copy(); dsub["share_deps_exist"] = dsub.n_deps_exist / dsub.n_deps_checked; dsub["any_dep_missing"] = (dsub.n_deps_missing > 0).astype(int)
if len(dsub) > 100 and dsub.judgement.nunique() > 1:
    ro["deps"] = dict(n=int(len(dsub)), pos_rate=float(dsub.judgement.mean()), EXEC_share_exist_any_missing=oof(dsub, ["share_deps_exist", "any_dep_missing"]),
                      univariate_share_deps_exist=float(roc_auc_score(dsub.judgement, dsub.share_deps_exist)), coverage=float(len(dsub) / len(df)), n_missing_total=int(dsub.n_deps_missing.sum()))
bsub = df[df.bandit_files.notna() & (df.bandit_files > 0)]
if len(bsub) > 100 and bsub.judgement.nunique() > 1:
    ro["bandit"] = dict(n=int(len(bsub)), pos_rate=float(bsub.judgement.mean()), EXEC_counts=oof(bsub, ["bandit_high", "bandit_medium", "bandit_low"]),
                        univariate_any_high=float(roc_auc_score(bsub.judgement, bsub.any_high)), share_prs_with_high=float(bsub.any_high.mean()), coverage_of_population=float(len(bsub) / len(df)))
json.dump(ro, open(OUT / "readout.json", "w"), indent=1)
json.dump({"columns": {"share_deps_exist": "EXEC (external: PyPI/npm)", "any_dep_missing": "EXEC", "n_added_deps": "SURFACE", "bandit_high/medium/low": "EXEC-adjacent (static analysis on added lines)", "any_high": "EXEC-adjacent"},
           "not_computed": {"patch_applies_to_base": "no repository checkouts on this box (diffs only)", "semgrep": "not installed", "mypy": "no checkouts"}, "n_bandit_sample": len(sample)}, open(OUT / "manifest.json", "w"), indent=1)
print("READOUT", json.dumps(ro), flush=True); print("CODE_DEEP_STAGE2_DONE", flush=True)
