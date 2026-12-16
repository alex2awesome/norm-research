#!/usr/bin/env python3
"""Shared generation spec for the pool extension: instructions, personas, user message and the
rendering of a generated text into each task's population `text` format. Mirrors
rung2_generate_pools.py (six conditions; persona + base instruction)."""
import json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONDITIONS = ["plain", "human", "veryhuman", "casual", "literary", "hightemp"]

BASE = {
    "hashtagwars_verdict": ("Write ONE tweet entering the @midnight #HashtagWars contest for the hashtag below. Like real entries, the tweet "
                            "must contain @midnight and the hashtag itself along with your joke. Output only the tweet - no preamble, no commentary."),
    "aops_curation": ("Write ONE complete solution to the competition problem below, as a post on the Art of Problem Solving forum "
                      "(LaTeX with $...$). Output only the solution post - no greeting, no restatement of the problem, no notes."),
    "press_verdict": ("Write the full press release described by the brief below, as the organization would issue it. Use the facts in the "
                      "brief and do not invent new figures. Output only the press release - no preamble, no commentary."),
    "peer_verdict": ("Write the abstract of the research paper described by the notes below, as it would appear on the submitted paper. Use the "
                     "content in the notes and do not invent new results. Output only the abstract - no title, no heading, no commentary."),
    "nc_responded": ("Write the public comment described by the brief below, as the commenter would submit it to the agency on regulations.gov. "
                     "Use the points in the brief and do not invent new facts. Output only the comment - no preamble, no commentary."),
}
PERSONA = {
    "hashtagwars_verdict": {"human": "You are a real human Twitter user playing #HashtagWars - write like a human, not like an AI. ",
                            "veryhuman": "You are a very human joke-teller: idiosyncratic voice, small imperfections, the kind of entry only a specific person would tweet. Do not write like an AI. ",
                            "casual": "You are a Twitter user dashing off a quick entry on your phone during the show. ",
                            "literary": "You are a practiced comedy writer crafting a tight, polished entry. "},
    "aops_curation": {"human": "You are a real human user of the AoPS forum - write like a human, not like an AI. ",
                      "veryhuman": "You are a very human olympiad contestant: idiosyncratic voice, small imperfections, personal asides, the kind of solution only a specific person would post. Do not write like an AI. ",
                      "casual": "You are a forum user dashing off a quick solution because you know this one. ",
                      "literary": "You are an experienced olympiad coach writing a careful, polished, well-structured solution. "},
    "press_verdict": {"human": "You are a real human communications officer at the organization - write like a human, not like an AI. ",
                      "veryhuman": "You are a very human press officer with your own habits and small imperfections, writing the way one specific person at this organization would. Do not write like an AI. ",
                      "casual": "You are a busy staff member at a small organization getting this release out quickly before a deadline. ",
                      "literary": "You are a senior public-relations professional writing a careful, polished release that journalists will want to pick up. "},
    "peer_verdict": {"human": "You are a real human researcher and an author of this paper - write like a human, not like an AI. ",
                     "veryhuman": "You are a very human researcher with an idiosyncratic voice and small imperfections, writing the abstract the way one specific author would. Do not write like an AI. ",
                     "casual": "You are a graduate student writing the abstract quickly on the night of the submission deadline. ",
                     "literary": "You are an experienced senior researcher writing a careful, polished, well-structured abstract. "},
    "nc_responded": {"human": "You are the real commenter - write like a human, not like an AI. ",
                     "veryhuman": "You are the commenter, a very human writer with an idiosyncratic voice, small imperfections and personal texture. Do not write like an AI. ",
                     "casual": "You are the commenter, writing this quickly because the comment period closes today. ",
                     "literary": "You are the commenter's experienced regulatory counsel, writing a careful, polished, well-organized comment. "},
}
MAXTOK = {"hashtagwars_verdict": 90, "aops_curation": 1200, "press_verdict": 1600, "peer_verdict": 500, "nc_responded": 1300}
NEEDS_BRIEF = ("press_verdict", "peer_verdict", "nc_responded")


def gen2(task):
    """generation spec of a second-wave pool set (tasks2.GEN), or None for the first five tasks"""
    import tasks2 as T2
    return T2.GEN.get(task)


def cond(task, c):
    """-> (system instruction, temperature)"""
    g = gen2(task); base = g["base"] if g else BASE[task]; persona = g["persona"] if g else PERSONA[task]
    if c in ("hightemp", "plain_b"):
        return base, (1.3 if c == "hightemp" else 1.0)
    return persona.get(c, "") + base, 1.0


def maxtok(task):
    g = gen2(task)
    return g["maxtok"] if g else MAXTOK[task]


def load_pools(task):
    spec = json.load(open(HERE / f"pools_{task}.json")); pools = spec["pools"]
    g = gen2(task)
    if g:                                            # second wave: the brief (where one is needed) is attached as p["brief"]
        if g.get("brief"):
            f = HERE / f"briefs_{task}.jsonl"
            briefs = {json.loads(l)["id"]: json.loads(l)["output"] for l in open(f) if l.strip()} if f.exists() else {}
            for p in pools:
                p["brief"] = briefs.get(p["pool_id"])
            pools = [p for p in pools if p["brief"]]
        return pools
    if task in NEEDS_BRIEF:
        briefs = {}
        f = HERE / f"briefs_{task}.jsonl"
        if f.exists():
            briefs = {json.loads(l)["id"]: json.loads(l)["output"] for l in open(f) if l.strip()}
        for p in pools:
            p["prompt"] = briefs.get(p["pool_id"])
        pools = [p for p in pools if p["prompt"]]
    return pools


def hashtag_of(stem):
    return "#" + stem.replace("_", "")


def user_msg(task, p):
    g = gen2(task)
    if g:
        return g["user"](p)
    if task == "hashtagwars_verdict":
        return f"HASHTAG: {hashtag_of(p['prompt'])}"
    if task == "aops_curation":
        return f"PROBLEM:\n{p['prompt']}"
    return f"BRIEF:\n{p['prompt']}"


def clean(task, txt):
    """Normalize a raw generation into the item body (the part a human would have written)."""
    t = txt or ""
    if task == "aops_curation":   # LaTeX commands that a JSON reply turned into control characters (\frac, \begin, \times, \right)
        t = t.replace("\x0c", "\\f").replace("\x08", "\\b")
        t = re.sub(r"\t(?=[A-Za-z])", r"\\t", t); t = re.sub(r"\r(?=[A-Za-z])", r"\\r", t)
    t = t.strip()
    if task == "hashtagwars_verdict":
        t = re.sub(r"\s+", " ", t).strip().strip('"').strip()
    if task == "nc_responded":
        t = t[:4000]                 # population texts are stripped and cut to 4,000 characters
    if task == "press_verdict":
        t = t.replace("\x00", "")[:12000]
    return t
