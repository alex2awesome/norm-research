#!/usr/bin/env python3
"""Refresh reviewable campaign tables; incomplete campaigns never get a verdict."""
import csv
import datetime as dt
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[3]
STATE=ROOT/"outputs/residual_battery/scaling"
RESULTS=ROOT/"methods/taste_decomposition/results/residual_battery"
CAVEATS={
    "bbc_mostread":"Original legacy anchor AUC .387; new C0 gate required.",
    "rr_community":"Original weak-anchor battery; instrument-limit interpretation remains possible.",
    "code_v3":"Source frame is marked POOLED_DO_NOT_QUOTE; report within-repository results and pooled sensitivity separately.",
    "chandra_cw_v2":"Pooled four-community fit can obscure within-community recovery.",
    "chandra_humor_v2":"Pooled five-community fit can obscure within-community recovery.",
    "si_v2":"Corrected v2 population; no published VAT reference; contaminated mined round excluded.",
    "kindle_scout":"113 E rows in three genre groups; frozen nested primary estimator is not estimable.",
    "journalism_tweets":"Appendix cell; complete v3 population and bank.",
    "press_verdict":"Historical prompt and all cached scores recovered; fresh C0 and a mixed Llama-70B joint/Gemma runner remain required."
}


def read(path,default=None):
    try:return json.loads(path.read_text())
    except (OSError,json.JSONDecodeError):return default  # Legacy owned writers are non-atomic.


def statistics_for(rows):
    """C1 shares are comparable; F shares stay separated by prompt protocol."""
    result={}
    for frame in ("ledger","F2"):
        eligible=[r for r in rows if (r.get(frame+"_gap_record") or 0)>=.02]
        def median(items,key):
            values=[r.get(frame+"_"+key) for r in items]
            values=[v for v in values if v is not None and math.isfinite(v)]
            return statistics.median(values) if values else None
        protocols={r["F_protocol"] for r in eligible}
        result[frame]=dict(n_eligible_completed=len(eligible),eligible_cells=[r["cell"] for r in eligible],
                           median_share_C1=median(eligible,"share_C1"),
                           F_by_protocol={p:dict(cells=[r["cell"] for r in eligible if r["F_protocol"]==p],
                                                median_share_F=median([r for r in eligible if r["F_protocol"]==p],"share_F"),
                                                fraction_share_F_above_half=sum((r.get(frame+"_share_F") or 0)>.5 for r in eligible if r["F_protocol"]==p)/sum(r["F_protocol"]==p for r in eligible),
                                                median_residual_share=median([r for r in eligible if r["F_protocol"]==p],"residual_share"))
                                          for p in sorted(protocols)})
    return result


def run():
    queue=read(STATE/"queue.json",{});status=read(STATE/"status.json",{})
    rows=[];completed=[];scoring_completed=[]
    required=list(dict.fromkeys([*queue.get("cells",{}),*queue.get("handoff_cells",[]),*queue.get("unresolved",{})]))
    for cell in required:
        pilot=cell in queue.get("handoff_cells",[])
        s=status.get("cells",{}).get(cell,{})
        r=read(RESULTS/f"readout_{cell}.json",{})
        supplement=read(RESULTS/f"supplement_{cell}.json",{}) if pilot else {}
        harmonized=read(RESULTS/f"harmonized_f_{cell}.json",{}) if pilot else {}
        harmonized_ready=harmonized.get("complete") and harmonized.get("C0_reproduction",{}).get("passed")
        gate=read(ROOT/"outputs/residual_battery"/cell/"c0_gate.json",{})
        row=dict(cell=cell,status=s.get("status","unresolved" if cell in queue.get("unresolved",{}) else "pending"),n_E=r.get("n_E"),
                 caveat=CAVEATS.get(cell),
                 F_protocol="pilot_raw_top20" if pilot and not harmonized_ready else "frozen_T0_masked",
                 F_harmonization_status=s.get("F_status") if pilot else "already_T0_protocol",
                 C0_passed=gate.get("passed"),H_complete=(RESULTS/f"h_gap_localization_{cell}.json").exists(),
                 C2_status=s.get("C2_status"),C3_status=s.get("C3_status"))
        h=read(RESULTS/f"h_gap_localization_{cell}.json",{})
        if h:
            row.update(n_E=h["n_E"],H_T=h["AUC"]["T"],H_VA=h["AUC"]["VA_nl"],H_VAT=h["AUC"]["VAT_nl"],
                       H_gap=h["check_mean_adv_equals_gap"]["gap_T_minus_VA"],H_baseline=h.get("baseline_kind"))
        valid=(supplement.get("complete") and supplement.get("C0_reproduction",{}).get("passed") and "F" in supplement) if pilot else (r.get("complete") and r.get("primary_readout_available",True) and r.get("C0_reproduction",{}).get("passed"))
        if valid or (r.get("complete") and r.get("C0_reproduction",{}).get("passed")):
            scoring_completed.append(cell)
        if valid:
            completed.append(cell)
            for frame,c in r["C1"].items():
                f=(harmonized if harmonized_ready else supplement)["F"][frame] if pilot else r["F"]["frames"][frame]
                if pilot and harmonized_ready:
                    row[frame+"_legacy_pilot_share_F"]=supplement["F"][frame]["share_F"]
                delta=c["delta_record_minus_sampled"] if pilot else c["delta_record_minus_improved"]
                share=delta/c["gap_record"] if c["gap_record"]>0 else None
                for key,value in dict(gap_record=c["gap_record"],delta_C1=delta,
                                      share_C1=share,share_F=f["share_F"],
                                      F_gain=f["gain"] if pilot else f["gain_VA_plus_F"],residual_share=f["residual_share"]).items():
                    row[frame+"_"+key]=value
        elif r.get("complete"):
            row["readout_limitation"]=r.get("primary_readout_limitation")
        if "E" in r:
            reliability=supplement.get("E_supplement",r["E"])
            for leg in ("E2_paraphrase_icc","E3_frame_icc"):
                row[leg]=reliability[leg]["median"]
            row["VA_reliability_flag"]=row["E2_paraphrase_icc"] is None or row["E2_paraphrase_icc"]<.6
        rows.append(row)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    RESULTS.mkdir(parents=True,exist_ok=True)
    with (RESULTS/"scaling_cross_task.csv").open("w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=fields);w.writeheader();w.writerows(rows)
    stats=statistics_for(rows)
    report=dict(updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                complete=status.get("all_complete",False),n_required=len(required),
                completed_cells=completed,scoring_completed_cells=scoring_completed,provisional_statistics=stats,unresolved=queue.get("unresolved"),
                gpu_launch_blocker=status.get("gpu_launch_blocker"),
                sensitivity_without_pooled_cells=statistics_for([r for r in rows if r["cell"] not in ("code_v3","chandra_cw_v2","chandra_humor_v2")]),
                excluded=queue.get("excluded"),rows=rows,
                protocol_note="C1 medians include validated pilots. Each pilot gets an isolated T0-protocol F-only pass after its original run finishes. Until those pass, F/residual medians remain separated by protocol. Completed harmonized results replace pilot F only in this aggregate; all original pilot outputs remain intact. Gap < .02 cells are excluded from share medians. Kindle's primary estimator remains unavailable.")
    if report["complete"]:
        med=stats["ledger"]["median_share_C1"]
        report["decision_rules"]=dict(C1="unavailable" if med is None else "sampled readout is first-order; candidate to rebase VA" if med>.5 else "report record and sampled readouts" if med>=.2 else "readout rival is small in median",
                                      F=stats["ledger"]["F_by_protocol"],
                                      unreliable_cells=[r["cell"] for r in rows if r.get("E2_paraphrase_icc") is not None and r["E2_paraphrase_icc"]<.6],
                                      reliability_unassessable=[r["cell"] for r in rows if r.get("E2_paraphrase_icc") is None],
                                      note="Results log only. Any paper change remains the user's decision.")
    temporary=RESULTS/"scaling_cross_task.json.tmp";temporary.write_text(json.dumps(report,indent=2)+"\n");temporary.replace(RESULTS/"scaling_cross_task.json")
    lines=["# Residual battery: live scaling readout", "",f"Updated {report['updated_utc']}.","",
           f"Validated scoring/reliability: {len(scoring_completed)}/{report['n_required']}; estimable primary gap readouts: {len(completed)}. Campaign complete: {report['complete']}.","",
           "No cross-task interpretation is issued until the required runs and conditional legs finish." if not report["complete"] else "All required runs and conditional legs have finished; paper sources remain untouched.","",
           "| Cell | Status | H | C0 passed | Ledger gap | C1 share | F share | Residual share |",
           "|---|---|---|---|---:|---:|---:|---:|"]
    def fmt(value):return "—" if value is None else f"{value:.4f}"
    if report["gpu_launch_blocker"]:
        lines[2:2]=["GPU launches blocked by a shared startup failure: "+json.dumps(report["gpu_launch_blocker"]),""]
    for r in rows:
        lines.append(f"| {r['cell']} | {r['status']} | {r['H_complete']} | {r['C0_passed']} | "+
                     " | ".join(fmt(r.get("ledger_"+key)) for key in ("gap_record","share_C1","share_F","residual_share"))+" |")
    lines += ["",report["protocol_note"],"","Unresolved:",""]
    lines += [f"- {key}: {value}" for key,value in queue.get("unresolved",{}).items()]
    lines += ["","Excluded:",""]+[f"- {key}: {value}" for key,value in queue.get("excluded",{}).items()]
    lines += ["","Cell caveats (also retained per CSV/JSON row):",""]+[f"- {key}: {value}" for key,value in CAVEATS.items() if key in required]
    lines += ["","## Exploratory H localization","",
              "Seed-0 grouped OOF on E; the stored-bank and reproduced-bank baselines are labeled in the CSV.","",
              "| Cell | E rows | T AUC | VA AUC | VAT AUC | T−VA |", "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        if "H_T" in row:
            lines.append(f"| {row['cell']} | {row['n_E']} | "+" | ".join(fmt(row[k]) for k in ("H_T","H_VA","H_VAT","H_gap"))+" |")
    if report["complete"]:
        lines += ["","## Decision-rule readout","",report["decision_rules"]["C1"]+".","",
                  "F shares remain separated by prompt protocol; a median above .5 with a majority of cells above .5 supports a criteria-list bottleneck, while a median below .2 supports the bank as a fair instrument.","",
                  "The directly fitted C1+F residuals are shown per cell above; recoveries are not added.","",
                  "Paraphrase ICC below .6: "+(", ".join(report["decision_rules"]["unreliable_cells"]) or "none")+"."]
    temporary=RESULTS/"scaling_cross_task.md.tmp";temporary.write_text("\n".join(lines)+"\n");temporary.replace(RESULTS/"scaling_cross_task.md")
    print("AGGREGATE_UPDATED",len(completed),"/",report["n_required"],flush=True)


if __name__=="__main__":run()
