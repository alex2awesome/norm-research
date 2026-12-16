"""Shared by make_fig12d_scaling_by_field.py and make_fig12e_scaling_by_model_group.py (not a figure).
  ensure_data()  re-runs _fig12de_data.py when its json is missing or older than the readout json, the fig12c team cache, or any closed-weight
                 team score file (pools_ext/{select,dense}_scores_*__{ag3,ag4o,ag4h,ag4s,ag4l,ag4t}.csv), or when the set of those files changed:
                 closed-weight teams scored on sk3 and fetched later are picked up on the next run of either figure script.
  tboot()        95% bootstrap over tasks (rows), NaN where a task lacks a position; its own seeded generator, so fig12c's draws are untouched.
"""
import glob, json, os, subprocess, sys, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PE = os.path.join(ROOT, "methods", "taste_decomposition", "rung2", "pools_ext")
DATA_JSON = os.path.join(HERE, "_fig12de_data.json"); DATA_PY = os.path.join(HERE, "_fig12de_data.py")
CLOSED_TAGS = ("ag3", "ag4o", "ag4h", "ag4s", "ag4l", "ag4t", "ag4p", "ag4a")
rng = np.random.default_rng(20261126); NB = 10000


def closed_score_files():
    return sorted(f for t in CLOSED_TAGS for k in ("select", "dense") for f in glob.glob(os.path.join(PE, f"{k}_scores_*__{t}.csv")))


def ensure_data(readout_json, team_json):
    deps = [readout_json, team_json] + closed_score_files()
    stale = not os.path.exists(DATA_JSON) or any(os.path.getmtime(f) > os.path.getmtime(DATA_JSON) for f in deps)
    if not stale:
        have = json.load(open(DATA_JSON))["closed_files"]
        now = {}
        for f in closed_score_files():
            b = os.path.basename(f)
            if b.startswith("select_scores_"):
                task, tag = b[len("select_scores_"):-4].rsplit("__", 1)
                if os.path.exists(os.path.join(PE, f"dense_scores_{task}__{tag}.csv")): now.setdefault(tag, []).append(task)
        stale = {t: sorted(v) for t, v in now.items()} != have
    if stale: print("fig12d/e data stale: running", DATA_PY, flush=True); subprocess.run([sys.executable, DATA_PY], check=True, cwd=HERE)
    return json.load(open(DATA_JSON))


def tboot(M):
    """M: tasks x positions -> (est, lo, hi) arrays; 95% bootstrap over tasks"""
    M = np.atleast_2d(np.asarray(M, float)); n = len(M); idx = rng.integers(0, n, (NB, n))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                  # a draw of only tasks that lack a position: NaN, ignored by nanpercentile
        bs = np.nanmean(M[idx], axis=1)
        return np.nanmean(M, 0), np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
