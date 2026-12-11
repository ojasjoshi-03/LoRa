"""Local single-slot experiment controller and approved evidence registration."""

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock, Thread
from typing import Literal
from uuid import uuid4

import psutil
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from .evidence import Artifact, Event, LEDGER, decode
from .execution_profiles import ML, PROFILES, PYTHON, ROOT, STORAGE, ExecutionRequest, inspect, resolve


ACTIVE = {"starting","running","cancellation_requested"}
JOB_ID = re.compile(r"studio-[0-9a-f]{32}\Z")


class Host(BaseModel):
    memory_available_bytes: int
    memory_total_bytes: int
    memory_load_percent: float
    disk_free_bytes: int
    logical_cpus: int | None
    device: Literal["cpu"]
    gpu_available: bool | None
    gpu_memory_available_bytes: int | None


class Asset(BaseModel):
    name: str
    available: bool


class Preflight(BaseModel):
    ready: bool
    configuration_valid: bool
    assets_available: bool
    blocking_reasons: list[str]
    resources: Host | None = None
    assets: list[Asset] = Field(default_factory=list)
    token: str | None = None


class ProfileDetails(BaseModel):
    id: str
    mode: Literal["lightweight","actual_model"]
    label: str
    config: dict
    fields: dict
    preflight: Preflight


class Launch(ExecutionRequest):
    token: str = Field(min_length=32,max_length=32)
    confirm_actual: bool = False


class Job(BaseModel):
    id: str
    profile_id: str
    state: Literal["starting","running","cancellation_requested","cancelled","completed","failed"]
    source: Literal["synthetic_simulation","actual_running_model","recorded_actual_model","unavailable"]
    started_at: str | None = None
    ended_at: str | None = None
    evidence_run_id: str | None = None
    failure_code: str | None = None


class JobTelemetry(BaseModel):
    job_id: str
    events: list[Event]


class RegisteredEvidence(BaseModel):
    evidence_run_id: str
    artifacts: list[Artifact]


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,allow_nan=False)+"\n",encoding="utf-8")
    # Windows temporarily denies replacement while a reader holds the file.
    # Keep the original record atomic while transient external handles release.
    for attempt in range(6):
        try:
            temp.replace(path)
            return
        except PermissionError as error:
            if getattr(error,"winerror",None) not in {5,32,33} or attempt==5:
                raise
            time.sleep(.02*(attempt+1))


def start_process(directory):
    return subprocess.Popen(
        [str(PYTHON),"-B","-m","dashboard.api.execution_worker",str(directory)], cwd=ML,
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
        env={**os.environ,"PYTHONPATH":str(ROOT),"HF_HUB_OFFLINE":"1","HF_DATASETS_OFFLINE":"1",
             "TOKENIZERS_PARALLELISM":"false","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
             "OPENBLAS_NUM_THREADS":"1","PYTHONHASHSEED":"0"},
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)


def kill_tree(pid):
    try:
        parent=psutil.Process(pid)
        descendants=parent.children(recursive=True)
        targets=[*descendants,parent]
        for process in targets:
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                continue
        _, alive=psutil.wait_procs(targets,timeout=3)
        for process in alive:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                continue
        _,alive=psutil.wait_procs(alive,timeout=2)
        return not alive
    except psutil.NoSuchProcess:
        return True
    except psutil.AccessDenied:
        return False


class Controller:
    def __init__(self, repo, spawn=start_process):
        self.repo=repo
        self.root=repo.root
        self.registry=repo.path(f"{STORAGE}/registry")
        self.runs=repo.path(f"{STORAGE}/runs")
        self.spawn=spawn
        self.lock=RLock()
        self.active_id=None
        self.process=None
        self.tokens={}
        self.recover()

    def meta(self, job_id):
        if not JOB_ID.fullmatch(job_id):
            raise HTTPException(404,"Unknown job")
        return self.registry/job_id

    def read(self, job_id):
        try:
            with self.lock:
                return json.loads((self.meta(job_id)/"job.json").read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise HTTPException(404,"Unknown job") from error

    def jobs(self):
        if not self.registry.is_dir():
            return []
        records=[self.read(path.name) for path in self.registry.iterdir()
                 if JOB_ID.fullmatch(path.name) and (path/"job.json").is_file()]
        return [Job.model_validate(job) for job in sorted(records,key=lambda job:job.get("started_at",""),reverse=True)]

    def recover(self):
        # A new API process does not adopt execution. Stop only a process whose
        # immutable creation time still matches the worker we originally owned.
        if not self.registry.is_dir():
            return
        for directory in self.registry.iterdir():
            if not JOB_ID.fullmatch(directory.name) or not (directory/"job.json").is_file():
                continue
            job=self.read(directory.name)
            if job["state"] not in ACTIVE:
                continue
            if self.stop_owned(job):
                self.release_runner_lock(job)
                job.update(state="failed",ended_at=now(),failure_code="controller_restarted")
                write(directory/"job.json",job)
            else:
                self.active_id=job["id"]

    def stop_owned(self, job):
        try:
            process=psutil.Process(job["pid"])
            if process.create_time()!=job.get("created"):
                return True
            return kill_tree(process.pid)
        except (psutil.NoSuchProcess,KeyError):
            return True
        except psutil.AccessDenied:
            return False

    def release_runner_lock(self, job):
        if job["profile_id"].startswith("synthetic"):
            return
        lock=ML/"outputs/.m7-2a-active"
        try:
            worker=json.loads((self.meta(job["id"])/"worker.json").read_text(encoding="utf-8"))["pid"]
            if not psutil.pid_exists(worker) and lock.read_text().strip()==str(worker):
                lock.unlink()
        except (OSError,ValueError,KeyError):
            return

    def check(self, request, issue_token=False):
        try:
            config=resolve(request,"profile-check",self.runs)
        except (ValueError,OSError) as error:
            return Preflight(ready=False,configuration_valid=False,assets_available=False,blocking_reasons=[str(error)])
        resources,assets,blockers=inspect(config,self.root)
        blockers=list(blockers)
        if self.active_id is not None:
            blockers.append("Another dashboard job owns the execution slot.")
        token=None
        if issue_token and not blockers:
            stamp=time.monotonic()
            self.tokens={key:value for key,value in self.tokens.items() if stamp-value[0]<120}
            if len(self.tokens)>=64:
                self.tokens.pop(next(iter(self.tokens)))
            token=uuid4().hex
            self.tokens[token]=(stamp,request.model_dump())
        return Preflight(ready=not blockers,configuration_valid=True,
                         assets_available=all(item["available"] for item in assets),
                         assets=assets,resources=resources,blocking_reasons=blockers,token=token)

    def launch(self, request):
        with self.lock:
            payload=ExecutionRequest(profile_id=request.profile_id,configuration=request.configuration)
            token=self.tokens.pop(request.token,None)
            if token is None or time.monotonic()-token[0]>=120 or token[1]!=payload.model_dump():
                raise HTTPException(409,"Run a fresh preflight for this exact configuration.")
            preflight=self.check(payload)
            if not preflight.ready:
                raise HTTPException(409,preflight.blocking_reasons[0])
            actual=not request.profile_id.startswith("synthetic")
            if actual and not request.confirm_actual:
                raise HTTPException(409,"Explicit confirmation is required to load a local model.")
            job_id="studio-"+uuid4().hex
            config=resolve(payload,job_id,self.runs)
            directory=self.meta(job_id)
            directory.mkdir(parents=True,exist_ok=False)
            self.runs.mkdir(parents=True,exist_ok=True)
            write(directory/"request.json",config)
            job=dict(id=job_id,profile_id=request.profile_id,state="starting",
                     source="actual_running_model" if actual else "synthetic_simulation")
            write(directory/"job.json",job)
            try:
                process=self.spawn(directory)
                created=psutil.Process(process.pid).create_time()
            except (OSError,psutil.Error):
                if "process" in locals() and process.poll() is None:
                    kill_tree(process.pid)
                job.update(state="failed",ended_at=now(),failure_code="worker_start_failed",source="unavailable" if actual else "synthetic_simulation")
                write(directory/"job.json",job)
                return Job.model_validate(job)
            job.update(state="running",started_at=now(),pid=process.pid,created=created)
            self.active_id,self.process=job_id,process
            write(directory/"job.json",job)
            Thread(target=self.watch,args=(job_id,process),daemon=True).start()
            return Job.model_validate(job)

    def watch(self, job_id, process):
        start=time.monotonic()
        job=self.read(job_id)
        actual=not job["profile_id"].startswith("synthetic")
        stop_reason=None
        while process.poll() is None:
            memory=psutil.virtual_memory()
            if time.monotonic()-start > (7200 if actual else 120):
                stop_reason="time_limit"
            elif memory.available<2**30 or memory.percent>=94:
                stop_reason="resource_pressure"
            if stop_reason:
                kill_tree(process.pid)
            time.sleep(.25)
        with self.lock:
            job=self.read(job_id)
            directory=self.meta(job_id)
            self.release_runner_lock(job)
            if process.returncode==0 and (directory/"outcome.json").is_file():
                try:
                    run=self.repo.run(self.runs/job_id)
                    config=json.loads((directory/"request.json").read_text(encoding="utf-8"))
                    saved=self.repo.json(f"{STORAGE}/runs/{job_id}/resolved_config.json")
                    outcome=json.loads((directory/"outcome.json").read_text(encoding="utf-8"))
                    expected_source="recorded_actual_model" if actual else "synthetic_simulation"
                    if run.id!=job_id or run.status!="completed" or run.source!=expected_source or saved!=config or outcome["status"]!="completed":
                        raise ValueError("Worker evidence does not match job")
                    (directory/"approved").touch(exist_ok=False)
                    job.update(state="completed",evidence_run_id=job_id,source=expected_source)
                except (OSError,ValueError,KeyError,IndexError,TypeError):
                    job.update(state="failed",failure_code="evidence_rejected")
            elif job["state"]=="cancellation_requested":
                job.update(state="cancelled")
            else:
                job.update(state="failed",failure_code=stop_reason or "execution_failed")
            if actual and job["state"]!="completed":
                job["source"]="unavailable"
            job["ended_at"]=now()
            write(directory/"job.json",job)
            self.active_id,self.process=None,None

    def cancel(self, job_id):
        with self.lock:
            job=self.read(job_id)
            if job["state"] not in ACTIVE:
                raise HTTPException(409,"This job is no longer active.")
            if self.active_id==job_id and self.process is not None and self.process.poll() is not None:
                raise HTTPException(409,"The worker has exited and its outcome is being verified.")
            directory=self.meta(job_id)
            if (directory/"outcome.json").is_file():
                raise HTTPException(409,"The worker has published its outcome and verification is in progress.")
            job["state"]="cancellation_requested"
            write(directory/"job.json",job)
        stopped=self.stop_owned(job)
        if not stopped:
            raise HTTPException(503,"Worker termination could not be confirmed.")
        with self.lock:
            if self.process is None and self.read(job_id)["state"]=="cancellation_requested":
                job.update(state="cancelled",ended_at=now(),source="unavailable" if job["source"]=="actual_running_model" else job["source"])
                self.release_runner_lock(job)
                write(directory/"job.json",job)
                self.active_id=None
        return Job.model_validate(self.read(job_id))

    def telemetry(self, job_id):
        job=self.read(job_id)
        path=self.repo.path(f"{STORAGE}/runs/{job_id}/events.jsonl")
        events=[]
        try:
            if path.stat().st_size>2*1024**2:
                raise HTTPException(409,"Telemetry exceeds the approved bound.")
            raw=path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return JobTelemetry(job_id=job_id,events=[])
        cfg=json.loads((self.meta(job_id)/"request.json").read_text(encoding="utf-8"))
        steps=0
        for line in raw.splitlines(keepends=True):
            if not line.endswith("\n"):
                break
            try:
                entry=decode(line)
                synthetic=job["profile_id"].startswith("synthetic")
                if entry["run_id"]!=job_id or entry["schema_version"]!="1.0" or entry["data_source"]!=("synthetic" if synthetic else "live"):
                    raise ValueError("Unexpected event identity")
                annotation=entry["extensions"][LEDGER]
                event=Event.model_validate({**entry,**annotation})
                if (entry["training_method"]!=cfg["training_method"] or entry["total_rounds"]!=cfg["rounds"]
                    or entry["clients_expected"]!=cfg["num_clients"] or event.round>cfg["rounds"]
                    or event.clients_completed>cfg["num_clients"] or annotation["aggregation_weights"]!=cfg["aggregation_weights"]
                    or not steps<=event.recorded_optimizer_steps<=cfg["rounds"]*cfg["num_clients"]*cfg["optimizer_steps_per_client_round"]
                    or entry["configuration"]["dp_enabled"] is not False or entry["configuration"]["masking_enabled"] is not False):
                    raise ValueError("Telemetry contradicts the approved configuration")
                steps=event.recorded_optimizer_steps
                events.append(event)
            except (ValueError,KeyError,TypeError):
                raise HTTPException(409,"Telemetry failed validation.") from None
        return JobTelemetry(job_id=job_id,events=events)


def execution_router(controller):
    router=APIRouter(prefix="/api/execution")

    def local_write(request: Request):
        origin=request.headers.get("origin")
        if origin is not None and origin not in {
            "http://127.0.0.1:8765","http://localhost:8765","http://127.0.0.1:5173","http://localhost:5173",
        }:
            raise HTTPException(403,"Execution requests require a local dashboard origin.")

    @router.get("/profiles",response_model=list[ProfileDetails])
    def profiles():
        results=[]
        with controller.lock:
            for id,(method,transport) in PROFILES.items():
                try:
                    config=resolve(ExecutionRequest(profile_id=id),"profile-check",controller.runs)
                except (OSError,ValueError):
                    config={}
                synthetic=method=="synthetic"
                results.append(ProfileDetails(id=id,mode="lightweight" if synthetic else "actual_model",
                    label=("Synthetic Flower" if synthetic else method.upper()+" CPU")+" · "+transport,
                    config={k:v for k,v in config.items() if k not in {"output_dir","run_id"}},
                    fields={"rounds":{"default":1,"min":1,"max":4},"seed":{"default":42,"min":0,"max":2**32-1}} if synthetic else {},
                    preflight=controller.check(ExecutionRequest(profile_id=id))))
        return results

    @router.post("/preflight",response_model=Preflight,dependencies=[Depends(local_write)])
    def preflight(request:ExecutionRequest):
        with controller.lock:
            return controller.check(request,issue_token=True)

    @router.post("/jobs",response_model=Job,status_code=202,dependencies=[Depends(local_write)])
    def launch(request:Launch):
        return controller.launch(request)

    @router.get("/jobs",response_model=list[Job])
    def jobs():
        return controller.jobs()

    @router.get("/jobs/{job_id}",response_model=Job)
    def job(job_id:str):
        return Job.model_validate(controller.read(job_id))

    @router.post("/jobs/{job_id}/cancel",response_model=Job,dependencies=[Depends(local_write)])
    def cancel(job_id:str):
        return controller.cancel(job_id)

    @router.get("/jobs/{job_id}/telemetry",response_model=JobTelemetry)
    def telemetry(job_id:str):
        return controller.telemetry(job_id)

    @router.get("/jobs/{job_id}/evidence",response_model=RegisteredEvidence)
    def evidence(job_id:str):
        job=controller.read(job_id)
        if job.get("evidence_run_id")!=job_id:
            raise HTTPException(404,"No approved evidence for this job")
        run=controller.repo.run(controller.runs/job_id)
        return RegisteredEvidence(evidence_run_id=job_id,artifacts=run.artifacts)

    return router
