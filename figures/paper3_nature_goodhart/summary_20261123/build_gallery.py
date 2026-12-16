"""Builds index.html for the summary figures from the <name>.json sidecars.   python3 build_gallery.py"""
import glob, html, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
F = sorted((json.load(open(f)) for f in glob.glob(os.path.join(HERE, "fig*.json"))), key=lambda j: j["name"])
VOC = [("Purple", "tacit value and the full model; dark purple is closed-weight generators, light purple is open-weight generators"), ("Blue", "the articulated model"),
       ("Ink and grey", "human-written text and reference lines"), ("Filled marker, solid line", "generated text"), ("Hollow marker, dotted line", "human-written text"),
       ("Dashed line", "the smallest tier of a model line"), ("Diamond", "an estimate pooled over tasks or models"), ("Small faint dot or thin faint line", "one task or one generator"),
       ("Interval", "95% bootstrap, drawn as a thin line"), ("Horizontal or vertical ink line", "zero (the human reference level) or chance")]
css = """body{font:15px/1.5 -apple-system,Helvetica,Arial,sans-serif;color:#1a1a1a;background:#fff;max-width:900px;margin:32px auto;padding:0 16px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:44px 0 6px}p.sub{color:#6e6e6e;margin:0 0 20px}figure{margin:10px 0 0}img{max-width:100%;border:1px solid #dedede}
figcaption{font-size:13px;color:#333;margin-top:8px}.files{font-size:12px;color:#6e6e6e;margin-top:4px}table{border-collapse:collapse;font-size:13px}td{padding:2px 14px 2px 0;vertical-align:top}td:first-child{font-weight:600;white-space:nowrap}"""
out = [f"<!doctype html><meta charset=utf-8><title>Summary figures</title><style>{css}</style><h1>Summary figures, generated-text results</h1>",
       f"<p class=sub>{len(F)} figures, one claim each. Every figure uses the same vocabulary:</p><table>" + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in VOC) + "</table>"]
for j in F:
    n = j["name"]; img = f"{n}.preview.png"
    out.append(f"<h2>{html.escape(j['takeaway'])}</h2><figure><img src='{img}' style='width:{min(100, round(j['width_mm'] / 183 * 100))}%'><figcaption>{html.escape(j['caption'])}</figcaption>"
               f"<div class=files>{n}: <a href='{n}.pdf'>PDF</a>, <a href='{n}.png'>PNG 600 dpi</a>, script make_{n}.py, {j['width_mm']} x {j['height_mm']} mm; data: {', '.join(j['sources'])}</div></figure>")
open(os.path.join(HERE, "index.html"), "w").write("\n".join(out)); print(len(F), "figures ->", os.path.join(HERE, "index.html"))
