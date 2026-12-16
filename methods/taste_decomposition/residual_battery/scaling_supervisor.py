#!/usr/bin/env python3
"""Durable scaling queue on sk3; respects the three handoff chains and two-card cap.

Only cells explicitly marked ready in queue.json may run. Progress, exit status and
required artifacts (not a log marker alone) determine completion. No process is killed.
Scientific gate failures are surfaced for repair; temporary engine failures can resume.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STATE=ROOT/"outputs/residual_battery/scaling"
LOGS=STATE/"logs"
ENV_ROOT=Path("/lfs/skampere3/0/alexspan/envs")
GPU_PY=ENV_ROOT/"gemma4/bin/python"
CPU_PY=ENV_ROOT/"ai_usage/bin/python"
HANDOFF={"cw":3519714,"peer":3522449,"a3":3522450}

def is_gpu(kind):
    return kind=="gpu" or kind.endswith("_gpu")


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write(path,value):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def process_args(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0",b" ").decode()
    except (FileNotFoundError,PermissionError):
        return ""


def handoff_reservations():
    # A3 waits for cw: those chains reserve ONE sequential lane, never two.
    live={key:bool("chain" in process_args(pid) and "sk3.sh" in process_args(pid)) for key,pid in HANDOFF.items()}
    return int(live["peer"])+int(live["cw"] or live["a3"]),live


def gpu_candidates():
    try:
        p=subprocess.run(["nvidia-smi","--query-gpu=index,memory.free,memory.total","--format=csv,noheader,nounits"],
                         capture_output=True,text=True,check=True,timeout=20)
    except (OSError,subprocess.SubprocessError) as error:
        print(now(),"GPU resource check failed; waiting:",str(error),flush=True)
        return []
    cards=[]
    for line in p.stdout.splitlines():
        gpu,free,total=map(int,line.split(","))
        if free>=72000:
            cards.append((free,gpu,total))
    return sorted(cards,reverse=True)


def runtime_env(gpu=None):
    """Redirect library-specific caches without changing the user's HOME."""
    base=ENV_ROOT.parent
    cache=base/".cache"
    env=os.environ.copy()
    env.update(NR_REPO=str(ROOT),HF_HUB_OFFLINE="1",HF_HOME="/lfs/skampere3/0/shared_hf_cache",
               VLLM_WORKER_MULTIPROC_METHOD="spawn",CUDA_DEVICE_ORDER="PCI_BUS_ID",
               OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="1",
               XDG_CACHE_HOME=str(cache),VLLM_CACHE_ROOT=str(cache/"vllm"),
               VLLM_CONFIG_ROOT=str(cache/"vllm_config"),VLLM_NO_USAGE_STATS="1",
               TRITON_CACHE_DIR=str(cache/"triton"),
               FLASHINFER_WORKSPACE_BASE=str(base),
               TORCHINDUCTOR_CACHE_DIR=str(cache/"torchinductor"),
               TORCH_EXTENSIONS_DIR=str(cache/"torch_extensions"),
               CUDA_CACHE_PATH=str(cache/"cuda"))
    env["CUDA_VISIBLE_DEVICES"]="" if gpu is None else str(gpu)
    return env


def infrastructure_failure(log):
    """Stop further GPU launches on a shared setup failure, preserving CPU work."""
    if "PermissionError" in log:return "filesystem_permissions"
    if "ModuleNotFoundError" in log:return "missing_dependency"
    transient=any(x in log for x in ("out of memory","EngineDeadError","Free memory on device","CUDA error"))
    if "Engine core initialization failed" in log and not transient:return "engine_initialization"
    return None


def launch(cell,kind,gpu=None,util=None,attempt=1):
    structure=kind.startswith(("C2_","C3_"))
    script="scaling_structure.py" if structure else "scaling_harmonize_f.py" if kind.startswith("F_") else {"gpu":"scaling_rescore.py","cpu":"scaling_readout.py","extensions":"scaling_cpu.py","post_extensions":"scaling_cpu.py","pilot_cpu":"scaling_pilot_supplement.py"}[kind]
    cmd=[str(GPU_PY if is_gpu(kind) else CPU_PY),"-u",str(HERE/script),"--cell",cell]
    if kind=="gpu":
        cmd += ["--legs","record,holistic,sampled,frame,para","--gpu-mem",str(util),"--max-num-seqs","48","--chunk","12000"]
    if structure:
        cmd += ["--leg",kind.split("_")[0]]
        cmd += ["--gpu-mem",str(util)] if is_gpu(kind) else ["--readout"]
    if kind.startswith("F_"):
        cmd += ["--gpu-mem",str(util)] if is_gpu(kind) else ["--readout"]
    if kind=="post_extensions":
        cmd += ["--legs","H"]
    env=runtime_env(gpu if is_gpu(kind) else None)
    log=LOGS/f"{cell}.{kind}.attempt{attempt}.log"
    with log.open("w") as fh:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True)
    return p,dict(pid=p.pid,kind=kind,cell=cell,gpu=gpu,util=util,log=str(log),started_utc=now(),attempt=attempt)


def artifact_done(cell,kind,started_utc=None):
    out=ROOT/"outputs/residual_battery"/cell
    try:
        if kind.startswith("F_"):
            if is_gpu(kind):return (ROOT/"outputs/residual_battery/scaling/harmonized_F"/cell/"holistic.npz").exists()
            return json.loads((ROOT/"methods/taste_decomposition/results/residual_battery"/f"harmonized_f_{cell}.json").read_text()).get("complete") is True
        if started_utc and kind in ("pilot_cpu","extensions","post_extensions"):
            filename=f"supplement_{cell}.json" if kind=="pilot_cpu" else f"cpu_extensions_{cell}.json"
            path=ROOT/"methods/taste_decomposition/results/residual_battery"/filename
            if path.stat().st_mtime<dt.datetime.fromisoformat(started_utc).timestamp():return False
        if kind=="pilot_cpu":
            j=json.loads((ROOT/"methods/taste_decomposition/results/residual_battery"/f"supplement_{cell}.json").read_text())
            return j.get("complete") is True and "F" in j and "E_supplement" in j
        if kind in ("extensions","post_extensions"):
            return (ROOT/"methods/taste_decomposition/results/residual_battery"/f"cpu_extensions_{cell}.json").exists()
        if kind.startswith(("C2_","C3_")):
            leg,hardware=kind.split("_")
            if hardware=="gpu":
                return (out/f"{leg}.npz").exists()
            return json.loads((ROOT/"methods/taste_decomposition/results/residual_battery"/f"{leg.lower()}_{cell}.json").read_text()).get("complete") is True
        if kind=="cpu":
            j=json.loads((ROOT/"methods/taste_decomposition/results/residual_battery"/f"readout_{cell}.json").read_text())
            return j.get("complete") is True and j["C0_reproduction"].get("passed") is True
        gate=json.loads((out/"c0_gate.json").read_text())
        manifest=json.loads((out/"manifest.json").read_text())
        if not gate["passed"] or not (out/"holistic.npz").exists():
            return False
        return all((out/f"{leg}__{block['tag']}.npz").exists()
                   for block in manifest["blocks"] for leg in ("record","sampled","para1","para2","para3","frame_critfirst","frame_neutral"))
    except (OSError,KeyError,ValueError):
        return False


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--once",action="store_true");a=ap.parse_args()
    STATE.mkdir(parents=True,exist_ok=True);LOGS.mkdir(exist_ok=True)
    lock=(STATE/"supervisor.lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state_file=STATE/"status.json"
    state=json.loads(state_file.read_text()) if state_file.exists() else dict(cells={},active={})
    children={}
    while True:
        queue=json.loads((STATE/"queue.json").read_text())
        for cell in queue["cells"]:
            state["cells"].setdefault(cell,dict(status="pending",gpu_attempts=0,cpu_attempts=0))
        for cell in queue.get("handoff_cells",[]):
            state["cells"].setdefault(cell,dict(status="awaiting_handoff_readout",gpu_attempts=0,cpu_attempts=0))
            state["cells"][cell].setdefault("F_status","pending")
        for key,job in list(state["active"].items()):
            proc=children.get(key)
            alive=proc.poll() is None if proc else "scaling_" in process_args(job["pid"])
            if alive:
                continue
            rc=proc.returncode if proc else None
            row=state["cells"][job["cell"]]
            success=artifact_done(job["cell"],job["kind"],job.get("started_utc"))
            if is_gpu(job["kind"]) and not (success and rc in (0,None)):
                failure_log=Path(job["log"]).read_text(errors="replace")
                reason=infrastructure_failure(failure_log)
                if reason:
                    state["gpu_launch_blocker"]=dict(reason=reason,cell=job["cell"],log=job["log"],detected_utc=now())
                    print(now(),"GPU_LAUNCHES_BLOCKED",reason,job["log"],flush=True)
            if job["kind"]=="pilot_cpu":
                row["status"]="complete" if success and rc in (0,None) else "needs_attention"
                row["cpu_extensions_complete"]=row["post_extensions_complete"]=row["status"]=="complete"
                row["last_log"]=job["log"];del state["active"][key];continue
            if job["kind"] in ("extensions","post_extensions"):
                prefix="cpu_extensions" if job["kind"]=="extensions" else "post_extensions"
                row[prefix+"_complete"]=bool(success and rc in (0,None))
                if not row[prefix+"_complete"]:
                    row[prefix+"_error"]=job["log"]
                del state["active"][key]
                continue
            if job["kind"].startswith(("C2_","C3_","F_")):
                leg,hardware=job["kind"].split("_")
                row[leg+"_status"]=("scored" if hardware=="gpu" else "complete") if success and rc in (0,None) else "needs_attention"
                if row[leg+"_status"]=="needs_attention":
                    tail=Path(job["log"]).read_text(errors="replace")[-30000:]
                    transient=any(x in tail for x in ("out of memory","EngineDeadError","Free memory on device","CUDA error"))
                    if transient and job.get("attempt",1)<4:
                        row[leg+"_status"]="pending" if hardware=="gpu" else "scored"
                    row[leg+"_failure_tail"]=tail[-2500:]
                row[leg+"_log"]=job["log"]
                del state["active"][key]
                continue
            row["last_exit_code"]=rc;row["last_log"]=job["log"]
            if success and rc in (0,None):
                row["status"]="gpu_complete" if job["kind"]=="gpu" else "complete"
            else:
                text=Path(job["log"]).read_text(errors="replace")[-30000:]
                transient=any(x in text for x in ("out of memory","EngineDeadError","Free memory on device","CUDA error"))
                retry=transient and row[job["kind"]+"_attempts"]<4
                row["status"]=("pending" if job["kind"]=="gpu" else "gpu_complete") if retry else "needs_attention"
                row["failure_tail"]=text[-2500:]
            row["updated_utc"]=now()
            del state["active"][key]
        reserved,legacy=handoff_reservations()
        state["handoff_chains"]=legacy;state["handoff_reserved_lanes"]=reserved
        own_gpu=sum(is_gpu(j["kind"]) for j in state["active"].values())
        own_cpu=sum(not is_gpu(j["kind"]) for j in state["active"].values())
        for cell in queue.get("handoff_cells",[]):
            row=state["cells"][cell]
            if own_cpu>=2 or row["status"]!="awaiting_handoff_readout":continue
            path=ROOT/"methods/taste_decomposition/results/residual_battery"/f"readout_{cell}.json"
            try:ready=all(k in json.loads(path.read_text()) for k in ("C1","E","F"))
            except (OSError,ValueError):ready=False
            if not ready:continue
            proc,job=launch(cell,"pilot_cpu");key=f"{cell}:pilot_cpu"
            children[key]=proc;state["active"][key]=job;row["status"]="running_pilot_cpu";own_cpu+=1
        for cell in queue.get("handoff_cells",[]):
            row=state["cells"][cell]
            if row["status"]!="complete" or row.get("F_status") in ("complete","needs_attention","running_gpu","running_cpu"):continue
            if row.get("F_status")=="scored":
                if own_cpu>=2:continue
                kind="F_cpu";gpu=util=None;own_cpu+=1
            else:
                if reserved+own_gpu>=2 or state.get("gpu_launch_blocker"):continue
                occupied={j["gpu"] for j in state["active"].values() if is_gpu(j["kind"])}
                cards=[card for card in gpu_candidates() if card[1] not in occupied]
                if not cards:continue
                free,gpu,total=cards[0];util=min(.48,math.floor((free-5000)/total*1000)/1000)
                kind="F_gpu";own_gpu+=1
            row[kind+"_attempts"]=row.get(kind+"_attempts",0)+1
            proc,job=launch(cell,kind,gpu,util,row[kind+"_attempts"]);key=f"{cell}:{kind}"
            children[key]=proc;state["active"][key]=job
            row["F_status"]="running_gpu" if is_gpu(kind) else "running_cpu"
            print(now(),"launched",cell,kind,"pid",proc.pid,"gpu",gpu,flush=True)
        for cell,config in queue["cells"].items():
            row=state["cells"][cell]
            if not config.get("ready") or row["status"] in ("complete","needs_attention","running_gpu","running_cpu"):
                continue
            if row["status"]=="pending" and reserved+own_gpu<2 and not state.get("gpu_launch_blocker"):
                try:
                    cards=gpu_candidates()
                    occupied={j["gpu"] for j in state["active"].values() if is_gpu(j["kind"])}
                    cards=[card for card in cards if card[1] not in occupied]
                except (OSError,subprocess.SubprocessError) as e:
                    state["resource_error"]=str(e);cards=[]
                if not cards:
                    continue
                free,gpu,total=cards[0]
                util=min(.48,math.floor((free-5000)/total*1000)/1000)
                kind="gpu";own_gpu+=1
            elif row["status"]=="gpu_complete" and own_cpu<2:
                kind="cpu";gpu=util=None;own_cpu+=1
            else:
                continue
            row[kind+"_attempts"]+=1
            proc,job=launch(cell,kind,gpu,util,row[kind+"_attempts"])
            key=f"{cell}:{kind}";children[key]=proc;state["active"][key]=job
            row["status"]=f"running_{kind}";row["updated_utc"]=now()
            print(now(),"launched",cell,kind,"pid",proc.pid,"gpu",gpu,flush=True)
        for cell,config in queue["cells"].items():
            row=state["cells"][cell];key=f"{cell}:extensions"
            if not config.get("ready") or own_cpu>=2 or key in state["active"] or row.get("cpu_extensions_complete") or row.get("cpu_extensions_error"):
                continue
            proc,job=launch(cell,"extensions")
            children[key]=proc;state["active"][key]=job;own_cpu+=1
            print(now(),"launched",cell,"CPU extensions",proc.pid,flush=True)
        for cell in list(queue["cells"])+queue.get("handoff_cells",[]):
            row=state["cells"][cell]
            if row["status"]!="complete":
                continue
            if row.get("cpu_extensions_complete") and not row.get("post_extensions_complete") and not row.get("post_extensions_error") and own_cpu<2 and f"{cell}:post_extensions" not in state["active"]:
                proc,job=launch(cell,"post_extensions")
                key=f"{cell}:post_extensions";children[key]=proc;state["active"][key]=job;own_cpu+=1
            first_trigger=f"supplement_{cell}.json" if cell in queue.get("handoff_cells",[]) else f"readout_{cell}.json"
            for leg,trigger_file in (("C2",first_trigger),("C3",f"c2_{cell}.json")):
                if leg=="C3" and row.get("C2_status")!="complete":
                    if row.get("C2_status")=="not_eligible":row["C3_status"]="not_eligible"
                    continue
                if row.get(leg+"_status") in ("complete","not_eligible","needs_attention","running_gpu","running_cpu"):
                    continue
                trigger=json.loads((ROOT/"methods/taste_decomposition/results/residual_battery"/trigger_file).read_text())
                if not trigger.get(leg+"_eligible"):
                    row[leg+"_status"]="not_eligible";continue
                if row.get(leg+"_status")=="scored":
                    if own_cpu>=2:continue
                    kind=leg+"_cpu";gpu=util=None;own_cpu+=1
                else:
                    if reserved+own_gpu>=2 or state.get("gpu_launch_blocker"):continue
                    occupied={j["gpu"] for j in state["active"].values() if is_gpu(j["kind"])}
                    cards=[c for c in gpu_candidates() if c[1] not in occupied]
                    if not cards:continue
                    free,gpu,total=cards[0];util=min(.48,math.floor((free-5000)/total*1000)/1000)
                    kind=leg+"_gpu";own_gpu+=1
                row[kind+"_attempts"]=row.get(kind+"_attempts",0)+1
                proc,job=launch(cell,kind,gpu,util,row[kind+"_attempts"])
                key=f"{cell}:{kind}";children[key]=proc;state["active"][key]=job
                row[leg+"_status"]="running_gpu" if is_gpu(kind) else "running_cpu"
                print(now(),"launched",cell,kind,"pid",proc.pid,flush=True)
        state["updated_utc"]=now()
        state["handoff_A3_readout_present"]=(ROOT/"outputs/residual_battery/a3_so_bounty/a3_readout.json").exists()
        state["full_identity_complete"]={}
        for cell in queue.get("required_full_identity",[]):
            try:
                result=json.loads((ROOT/"methods/taste_decomposition/results/residual_battery"/f"g_individual_taste_{cell}_fullpopulation.json").read_text())
                state["full_identity_complete"][cell]=result.get("complete") is True
            except (OSError,ValueError):
                state["full_identity_complete"][cell]=False
        # No success marker while a required cell lacks validated readouts.
        state["all_complete"]=all(v["status"]=="complete" and v.get("cpu_extensions_complete") and v.get("post_extensions_complete")
                                   and v.get("C2_status") in ("complete","not_eligible") and v.get("C3_status") in ("complete","not_eligible")
                                   and (cell not in queue.get("handoff_cells",[]) or v.get("F_status")=="complete")
                                   for cell,v in state["cells"].items()) and not queue.get("unresolved") and state["handoff_A3_readout_present"] and all(state["full_identity_complete"].values())
        write(state_file,state)
        # Keep a durable table current even while individual readouts are pending.
        from scaling_aggregate import run as aggregate
        aggregate()
        if a.once or state["all_complete"]:
            return
        time.sleep(30)


if __name__=="__main__":
    main()
