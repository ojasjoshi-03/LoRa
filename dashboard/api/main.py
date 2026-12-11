import os
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel

from .evidence import Adapter, Artifact, Capability, Comparison, EvidenceRepository, Event, Overview, Run
from .mechanisms import router as mechanisms_router
from .execution import Controller, execution_router
from .inference import EXPORTS, Objective, Playground, objectives, playground, validated_export


class Health(BaseModel):
    status: str
    ready: bool
    evidence_issue_count: int


class Resources(BaseModel):
    source: str = "local_system_inspection"
    logical_cpus: int | None
    memory_total_bytes: int
    memory_available_bytes: int
    gpu_utilization_percent: int | None = None


def create_app(repository=None):
    base = Path(__file__).resolve().parents[1]
    repo = repository or EvidenceRepository(os.environ.get("FEDALIGN_EVIDENCE_ROOT", base.parent / "member2_llm"))
    controller = Controller(repo)

    @asynccontextmanager
    async def lifespan(_):
        yield
        if controller.active_id:
            try:
                controller.cancel(controller.active_id)
            except HTTPException:
                pass

    app = FastAPI(title="FedAlign Evidence API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1","localhost"])
    app.include_router(mechanisms_router)
    app.include_router(execution_router(controller))

    @app.get("/api/inference", response_model=Playground)
    def inference():
        return playground(repo)

    @app.get("/api/inference/{study_id}/download")
    def inference_download(study_id: str):
        if study_id not in EXPORTS:
            raise HTTPException(status_code=404, detail="Inference export unavailable")
        try:
            study,original=validated_export(repo,study_id)
        except (OSError,TypeError,ValueError,KeyError,AttributeError) as error:
            raise HTTPException(status_code=404, detail="No validated inference export is available") from error
        return Response(content=original,media_type="application/json",headers={
            "Content-Disposition": f'attachment; filename="{Path(study.artifact).name}"',
        })

    @app.get("/api/objectives", response_model=list[Objective])
    def objective_review():
        return objectives()

    def get_run(run_id):
        for run in repo.overview().runs:
            if run.id == run_id:
                return run
        raise HTTPException(status_code=404, detail="Approved run unavailable")

    @app.get("/api/health", response_model=Health)
    def health():
        data = repo.overview()
        return Health(status="ok", ready=bool(data.runs), evidence_issue_count=len(data.issues))

    @app.get("/api/overview", response_model=Overview)
    def overview():
        return repo.overview()

    @app.get("/api/experiments", response_model=list[Run])
    def runs():
        return repo.overview().runs

    @app.get("/api/experiments/{run_id}", response_model=Run)
    def run(run_id: str):
        return get_run(run_id)

    @app.get("/api/experiments/{run_id}/events", response_model=list[Event])
    def events(run_id: str):
        return get_run(run_id).events

    @app.get("/api/experiments/{run_id}/model", response_model=Adapter | None)
    def model(run_id: str):
        return get_run(run_id).adapter

    @app.get("/api/comparison", response_model=Comparison | None)
    def comparison():
        return repo.overview().comparison

    @app.get("/api/capabilities", response_model=list[Capability])
    def capabilities():
        return repo.overview().capabilities

    @app.get("/api/resources", response_model=Resources)
    def resources():
        memory = psutil.virtual_memory()
        return Resources(logical_cpus=psutil.cpu_count(), memory_total_bytes=memory.total,
                         memory_available_bytes=memory.available)

    @app.get("/api/experiments/{run_id}/artifacts", response_model=list[Artifact])
    def artifacts(run_id: str):
        return get_run(run_id).artifacts

    @app.get("/api/experiments/{run_id}/artifacts/{artifact_id}")
    def download(run_id: str, artifact_id: str):
        run = get_run(run_id)
        data = {
            "events": {"run_id": run.id, "source": run.source,
                       "events": [item.model_dump(mode="json") for item in run.events]},
            "configuration": run.config.model_dump(mode="json"),
            "summary": {"run_id": run.id, "source": run.source, "status": run.status,
                        "rounds_completed": run.rounds_completed, "steps": run.steps,
                        "baseline_verified": run.baseline_verified},
            "approved-metrics": run.approved.model_dump(mode="json") if run.approved else None,
            "adapter-metadata": run.adapter.model_dump(mode="json") if run.adapter else None,
        }.get(artifact_id)
        artifact = next((item for item in run.artifacts if item.id == artifact_id), None)
        if artifact is None or data is None:
            raise HTTPException(status_code=404, detail="Approved artifact unavailable")
        return JSONResponse({"provenance": artifact.path, "data": data}, headers={
            "Content-Disposition": f'attachment; filename="{run.id}-{artifact_id}.json"',
        })

    dist = base / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="studio")
    return app


app = create_app()
