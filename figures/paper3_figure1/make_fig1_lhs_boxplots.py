#!/usr/bin/env python3
"""Derive the boxplots-only version of Figure 1 from the author's Figma export.

Reads fig1_shares_and_gaps.svg (the Figma export that is Figure 1), keeps the final copy of
the left-hand plot and its text (y-axis label, domain labels, legend), drops the inset
bar chart, the connector curves with their arrowheads and the annotation circles around
the Peer Review points, crops the canvas to the remaining ink, and writes
fig1_lhs_boxplots.svg + .pdf (rsvg-convert, the same converter used for Figure 1 itself).

Layout facts this relies on (checked 2026-10-05 against "smooth_arrows 1 (5)"):
  * the export stacks three copies of the plot; the last <g mask=...> is the final one;
  * the x axis ends at x = 690 SVG units and everything of the inset starts at x >= 700;
  * connectors are black-stroked, unfilled paths wider than 100 units; their arrowheads are
    small black-filled paths inside the plot; the annotation circles are stroked #333333;
  * text is outlined (no <text>), so top-level text paths are matched by position:
    y-axis label at x < 60, domain labels at y 410-440, legend labels at y > 450.
Run from anywhere: python3 figures/make_fig1_lhs_boxplots.py
"""
import os
import re
import subprocess
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "fig1_shares_and_gaps.svg")
OUT = os.path.join(HERE, "fig1_lhs_boxplots")

NS = "{http://www.w3.org/2000/svg}"
ET.register_namespace("", NS[1:-1])
NUM = re.compile(r"-?\d*\.?\d+(?:e-?\d+)?")


def bbox(el):
    xs, ys = [], []
    for e in el.iter():
        if e.tag == NS + "path" and e.get("d"):
            for cmd, args in re.findall(r"([MLHVCSQTAZmlhvcsqtaz])([^MLHVCSQTAZmlhvcsqtaz]*)", e.get("d")):
                vals = [float(v) for v in NUM.findall(args)]
                if cmd in "MLCSQT":
                    xs += vals[0::2]
                    ys += vals[1::2]
                elif cmd == "H":
                    xs += vals
                elif cmd == "V":
                    ys += vals
    return (min(xs), min(ys), max(xs), max(ys)) if xs and ys else None


def main():
    tree = ET.parse(SRC)
    root = tree.getroot()
    top = root[0]                      # the clip group that holds everything
    kids = list(top)
    plots = [k for k in kids if k.tag == NS + "g" and k.get("mask")]
    plot = plots[-1]                   # final copy of the plot
    print("plot copies in the export:", len(plots))

    # prune the inset, connectors, arrowheads and circles from the plot
    counts = {}
    for k in list(plot):
        bb = bbox(k)
        if not bb:
            continue
        x0, y0, x1, y1 = bb
        w, h = x1 - x0, y1 - y0
        why = None
        if x0 >= 700:
            why = "inset"
        elif k.get("stroke") == "black" and not k.get("fill") and w > 100:
            why = "connector"
        elif k.get("fill") == "black" and w < 15 and h < 15:
            why = "arrowhead"
        elif k.get("stroke") == "#333333":
            why = "circle"
        if why:
            counts[why] = counts.get(why, 0) + 1
            plot.remove(k)
    print("removed from the plot:", counts)
    plot.attrib.pop("mask", None)

    # keep the final plot plus the left-hand text; drop the other copies and the inset text
    keep = [plot]
    for k in kids:
        if k.tag != NS + "path":
            continue
        bb = bbox(k)
        if not bb:
            continue
        x0, y0, x1, y1 = bb
        if x1 < 60 or 410 <= y0 <= 440 or y0 > 450:
            keep.append(k)
    for k in kids:
        if k not in keep:
            top.remove(k)

    # crop the canvas to the remaining ink (the white background does not count)
    xs, ys = [], []
    for k in top:
        for e in ([k] if k.tag != NS + "g" else list(k)):
            if e.get("fill") == "white":
                continue
            bb = bbox(e)
            if bb:
                xs += [bb[0], bb[2]]
                ys += [bb[1], bb[3]]
    m = 6
    x0, y0, x1, y1 = min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m
    root.set("viewBox", f"{x0:.1f} {y0:.1f} {x1 - x0:.1f} {y1 - y0:.1f}")
    root.set("width", f"{x1 - x0:.1f}")
    root.set("height", f"{y1 - y0:.1f}")
    tree.write(OUT + ".svg", xml_declaration=False)
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", OUT + ".pdf", OUT + ".svg"], check=True)
    size = subprocess.run(["pdfinfo", OUT + ".pdf"], capture_output=True, text=True).stdout
    print("wrote", OUT + ".svg / .pdf;", [l for l in size.splitlines() if "Page size" in l][0].strip())


if __name__ == "__main__":
    main()
