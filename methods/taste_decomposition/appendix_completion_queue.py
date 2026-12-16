#!/usr/bin/env python3
"""Detached, artifact-checked appendix queue with explicit resource limits.

GPU identities are UUIDs: nvidia-smi and CUDA integer ordering need not agree.
Default to cards 6 and 7; resources.json can name additional available cards.
Wait for memory; never stop another job.
"""
from __future__ import annotations
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs/paper3_table_completion_20260929"
PY = "/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python"
# Physical GPU 4 is reserved: stay off it, even if a resource file lists it.
BLOCKED_GPU_INDICES = {4}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def environment(gpu=None, legacy_cuda_python=None):
    env = os.environ.copy()
    base = Path("/lfs/skampere3/0/alexspan")
    cache = base / ".cache"
    env.update(NR_REPO=str(ROOT), HF_HOME=str(cache/"huggingface"), HF_HUB_OFFLINE="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu or "",
        OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_NO_USAGE_STATS="1",
        XDG_CACHE_HOME=str(cache), VLLM_CACHE_ROOT=str(cache/"vllm"),
        VLLM_CONFIG_ROOT=str(cache/"vllm_config"), FLASHINFER_WORKSPACE_BASE=str(base),
        TORCHINDUCTOR_CACHE_DIR=str(cache/"torchinductor"), TORCH_EXTENSIONS_DIR=str(cache/"torch_extensions"),
        TRITON_CACHE_DIR=str(cache/"triton"), CUDA_CACHE_PATH=str(cache/"cuda"),
        DENSE_SPLIT_FRACTION_ATOL="1.0")
    if gpu and legacy_cuda_python:
        # This vLLM build parses visible devices as integers. Discover the CUDA
        # index by UUID, then verify the selected device before starting it.
        probe_env=env.copy();probe_env.pop("CUDA_VISIBLE_DEVICES",None)
        probe="import torch,json; print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]))"
        uuids=json.loads(subprocess.check_output([legacy_cuda_python,"-c",probe],env=probe_env,text=True))
        target=gpu.removeprefix("GPU-")
        env["CUDA_VISIBLE_DEVICES"]=str(uuids.index(target))
        check="import torch; print(str(torch.cuda.get_device_properties(0).uuid))"
        actual=subprocess.check_output([legacy_cuda_python,"-c",check],env=env,text=True).strip()
        assert actual==target,("CUDA device mismatch",gpu,actual)
    return env


def init():
    if (OUT/"queue.json").exists():
        raise RuntimeError("Queue exists; extend it explicitly instead of resetting results")
    jobs = []
    def cpu(name, mode, cell=None, deps=(), artifact=None):
        cmd = [PY,"-u",str(HERE/"appendix_completion.py"),mode]
        if cell: cmd += ["--cell",cell]
        jobs.append(dict(id=name,kind="cpu",argv=cmd,deps=list(deps),artifact=artifact))
    cpu("recover","recover",artifact="recovered_results.json")
    cpu("logo","logo",artifact="logo.json")
    cpu("bbc_decay","decay",artifact="bbc_placebo.json")
    for c in ("si_v2","cw_royalroad_verdict"):
        cpu("fusion_"+c,"fusion",c,artifact=c+"_fusion.json")
    for c in ("mathse_accepted_verdict","mathse_vote_score","nc_outcome","aops_curation","cw_community"):
        cpu("prepare_"+c,"temporal_prepare",c,artifact="temporal/"+c+"/manifest.json")
        jobs.append(dict(id="train_"+c,kind="gpu",deps=["prepare_"+c],
            argv=[PY,"-u",str(Path(__file__).resolve()),"train","--data-dir",str(OUT/"temporal"/c),"--cell",c],
            artifact="temporal/"+c+"/readout.json"))
    atomic(OUT/"queue.json",dict(created_utc=now(),jobs=jobs))


def train(data_dir, cell):
    d = Path(data_dir); run = d/"rm_out_seed42"
    if not (run/"TRAINING_FINISHED").exists():
        cmd = [PY,str(ROOT/"methods/dense/train_reward_model.py"),"--data_path",str(d/"data.csv"),
            "--split_dir",str(d/"split"),"--model_name","meta-llama/Llama-3.1-8B",
            "--lora_r","16","--lora_alpha","32","--learning_rate","5e-5","--batch_size","16",
            "--eval_batch_size","32","--gradient_accumulation_steps","1","--max_length","1024",
            "--epochs","2","--gradient-checkpointing","--selection_split","eval","--seed","42","--output_dir",str(run)]
        subprocess.run(cmd,check=True,cwd=ROOT)
        (run/"TRAINING_FINISHED").touch()
    if not (run/"preds_test.csv").exists() or not (run/"preds_eval.csv").exists():
        subprocess.run([PY,str(ROOT/"methods/dense/score_eval_dense_v4.py"),"--dir",str(d)],check=True,cwd=ROOT)
    if cell:
        subprocess.run([PY,str(HERE/"appendix_completion.py"),"temporal_readout","--cell",cell],check=True,cwd=ROOT)
    (run/"RUN_DONE").touch()
    print("APPENDIX_TRAIN_DONE",str(d),flush=True)


def cards():
    resource_path = OUT/"resources.json"
    resources = json.loads(resource_path.read_text()) if resource_path.exists() else {}
    allowed = resources.get("gpu_indices", [6,7])
    p = subprocess.run(["nvidia-smi","--query-gpu=index,uuid,memory.free","--format=csv,noheader,nounits"],
                       check=True,capture_output=True,text=True)
    found = []
    for line in p.stdout.splitlines():
        i,u,free = [s.strip() for s in line.split(",")]
        if int(i) in allowed and int(i) not in BLOCKED_GPU_INDICES and int(free)>90000:
            found.append((int(i),u,int(free)))
    return found


def run():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/"logs").mkdir(exist_ok=True)
    lock = (OUT/"queue.lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    statepath = OUT/"status.json"
    state = json.loads(statepath.read_text()) if statepath.exists() else dict(jobs={})
    # Adopt a previous supervisor's children without relaunching or killing them.
    definitions = {j["id"]:j for j in json.loads((OUT/"queue.json").read_text())["jobs"]}
    active = {}
    class Adopted:
        def __init__(self,pid,artifact,log):self.pid,self.artifact,self.log=pid,artifact,log
        def poll(self):
            p=Path(f"/proc/{self.pid}/stat")
            if p.exists() and p.read_text().split()[2]!="Z":return None
            text=Path(self.log).read_text(errors="replace")
            done=any(m in text for m in ("COMPLETION_JOB_DONE","SCALING_RUN_DONE","SCALING_READOUT_DONE","APPENDIX_TRAIN_DONE"))
            return 0 if done and self.artifact and self.artifact.exists() else 1
    for key,v in state["jobs"].items():
        if v["status"]=="running":
            args=Path(f"/proc/{v['pid']}/cmdline")
            j=definitions[key]
            # Match the exact queued script, including residual-battery workers.
            scripts=[a.encode() for a in j["argv"] if a.endswith(".py")]
            if args.exists() and any(s in args.read_bytes() for s in scripts):
                j=definitions[key]
                active[key]=(Adopted(v["pid"],OUT/j["artifact"] if j.get("artifact") else None,v["log"]),open(os.devnull,"w"),j)
            else:
                j=definitions[key]
                v["status"]="complete" if j.get("artifact") and (OUT/j["artifact"]).exists() else "needs_attention"
    while True:
        jobs=json.loads((OUT/"queue.json").read_text())["jobs"]
        for j in jobs:state["jobs"].setdefault(j["id"],dict(status="pending",attempts=0))
        retry=OUT/"retry.json"
        if retry.exists():
            request=json.loads(retry.read_text())
            for key,reason in request.items():
                row=state["jobs"][key]
                if row["status"]=="needs_attention":
                    row.setdefault("history",[]).append({k:v for k,v in row.items() if k!="history"})
                    row.update(status="pending",repair=reason)
            retry.rename(OUT/("retry_consumed_"+str(time.time_ns())+".json"))
        for key,(p,fh,j) in list(active.items()):
            rc=p.poll()
            if rc is None:continue
            fh.close(); row=state["jobs"][key]
            ok=rc==0 and (not j.get("artifact") or (OUT/j["artifact"]).exists())
            if ok and key.startswith("battery_readout_"):
                result=json.loads((OUT/j["artifact"]).read_text())
                ok=result.get("complete") is True and result.get("C0_reproduction",{}).get("passed") is True
            row.update(status="complete" if ok else "needs_attention",exit_code=rc,finished_utc=now())
            if not ok and j["kind"]=="gpu" and row["attempts"]<3:
                error=Path(row["log"]).read_text(errors="replace").lower()
                if "out of memory" in error or "free memory on device" in error:
                    row.setdefault("history",[]).append({k:v for k,v in row.items() if k!="history"})
                    row.update(status="pending",next_attempt_after=time.time()+120,
                               repair="Retry transient GPU memory failure after resource check; scientific gates unchanged")
            print(now(),key,row["status"],"exit",rc,flush=True)
            if j["kind"]=="gpu":
                with (ROOT/"gpu_ledger.txt").open("a") as f:f.write(f"{now()} | GPU={row['gpu_uuid']} | agent=codex-appendix | job={key} | RELEASE rc={rc}\n")
            del active[key]
        for j in jobs:
            key=j["id"];row=state["jobs"][key]
            if row["status"]!="pending":continue
            if time.time()<row.get("next_attempt_after",0):continue
            if any(state["jobs"][d]["status"]!="complete" for d in j["deps"]):continue
            running=sum(x[2]["kind"]==j["kind"] for x in active.values())
            resource_path=OUT/"resources.json"
            resources=json.loads(resource_path.read_text()) if resource_path.exists() else {}
            if running>=resources.get(j["kind"]+"_lanes",2):continue
            gpu=None
            if j["kind"]=="gpu":
                if shutil.disk_usage(OUT).free < 8*1024**3:continue
                busy={state["jobs"][k].get("gpu_uuid") for k in active}
                available=[c for c in cards() if c[1] not in busy]
                if not available:continue
                gpu=available[0][1]
            row["attempts"]+=1
            log=OUT/"logs"/f"{key}.attempt{row['attempts']}.log"
            fh=log.open("w")
            env=environment(gpu,j["argv"][0] if gpu and "gemma4" in j["argv"][0] else None)
            p=subprocess.Popen(j["argv"],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                stdout=fh,stderr=subprocess.STDOUT,start_new_session=True)
            active[key]=(p,fh,j)
            row.update(status="running",pid=p.pid,log=str(log),started_utc=now(),gpu_uuid=gpu)
            if gpu:
                with (ROOT/"gpu_ledger.txt").open("a") as f:f.write(f"{now()} | GPU={gpu} | agent=codex-appendix | job={key} | CLAIM\n")
            print(now(),"START",key,p.pid,gpu,flush=True)
        state["updated_utc"]=now();state["supervisor_pid"]=os.getpid()
        state["all_complete"]=all(v["status"]=="complete" for v in state["jobs"].values())
        atomic(statepath,state)
        if state["all_complete"]:print("APPENDIX_QUEUE_DONE",flush=True);break
        time.sleep(15)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=["init","run","train"])
    ap.add_argument("--data-dir");ap.add_argument("--cell");a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.mode=="init":init()
    elif a.mode=="run":run()
    else:train(a.data_dir,a.cell)
