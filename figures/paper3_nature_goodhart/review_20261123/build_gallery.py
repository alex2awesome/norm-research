#!/usr/bin/env python3
"""Builds index.html in this folder: every review figure (its 200 dpi preview) with its title, caption, source files and links to the PDF and 600 dpi PNG.
   python3 build_gallery.py        (run again after any figure is redrawn; reads the <name>.json files written by _common.save)"""
import glob, html, json, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ORDER = ["fig_all_tasks_overview", "fig_human_baseline", "fig_pick_symmetry_and_percentiles", "fig_other_outcomes", "fig_generators_closed_and_open", "fig_pretrained_vs_posttrained", "fig_stated_criteria",
         "fig_refit_and_mined_on_generated", "fig_length", "fig_pool_size_within_prompt", "fig_cue_nomination", "fig_recognize_by_checkpoint", "fig_teach", "fig_training_cause", "fig_human_text_convergent_validity", "fig_human_annotation_all_sets"]
F = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, "fig_*.json"))]
rank = lambda n: next((i for i, o in enumerate(ORDER) if n.startswith(o)), len(ORDER))
F.sort(key=lambda j: (rank(j["name"]), j["name"])); e = html.escape
cards = []
for k, j in enumerate(F, 1):
    n = j["name"]; src = "".join(f"<li><code>{e(os.path.relpath(s, ROOT))}</code></li>" for s in j["sources"])
    cards.append(f"""<section id="{e(n)}"><h2><span class="num">{k}</span> {e(j['title'])}</h2>
<a href="{e(n)}.png"><img src="{e(n)}.preview.png" alt="{e(j['title'])}" loading="lazy"></a>
<p class="cap">{e(j['caption'])}</p>
<p class="meta"><a href="{e(n)}.pdf">PDF</a> · <a href="{e(n)}.png">PNG, 600 dpi</a> · script <code>make_{e(n)}.py</code></p><details><summary>Result files read</summary><ul>{src}</ul></details></section>""")
toc = "".join(f'<li><a href="#{e(j["name"])}">{e(j["title"])}</a></li>' for j in F)
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Review figures, 23 November 2026</title>
<style>:root{{--ink:#1a1a1a;--mid:#6e6e6e;--rule:#dedede;--bg:#fff;--accent:#46237A}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 Arial,Helvetica,sans-serif}}main{{max-width:1040px;margin:0 auto;padding:28px 16px 80px}}
h1{{font-size:22px;margin:0 0 4px}}.sub{{color:var(--mid);margin:0 0 18px}}ol.toc{{columns:2;column-gap:32px;padding-left:22px;margin:0 0 28px;font-size:13.5px}}@media(max-width:700px){{ol.toc{{columns:1}}}}
a{{color:var(--accent)}}section{{border-top:1px solid var(--rule);padding:26px 0 8px}}h2{{font-size:16.5px;margin:0 0 12px}}.num{{display:inline-block;min-width:1.6em;color:var(--mid);font-weight:400}}
img{{max-width:100%;height:auto;display:block;border:1px solid var(--rule)}}.cap{{max-width:78ch;margin:12px 0 6px}}.meta,details{{color:var(--mid);font-size:13px}}code{{font-size:12px}}ul{{margin:6px 0}}</style></head>
<body><main><h1>Review figures for the results of 14 to 23 November 2026</h1>
<p class="sub">{len(F)} figures for author review; none is in the paper. Built {time.strftime('%Y-%m-%d %H:%M')}. Click a figure for the 600 dpi image.</p><ol class="toc">{toc}</ol>{''.join(cards)}</main></body></html>"""
open(os.path.join(HERE, "index.html"), "w").write(page); print(len(F), "figures ->", os.path.join(HERE, "index.html"))
