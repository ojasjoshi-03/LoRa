import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

from api.evidence import EvidenceRepository
import psutil

from api.execution import Controller, Launch, write
from api.execution_profiles import ExecutionRequest, resolve


GOOD_HOST={"memory_available_bytes":10**10,"memory_total_bytes":10**10,"memory_load_percent":30,
           "disk_free_bytes":10**10,"logical_cpus":2,"device":"cpu","gpu_available":None,"gpu_memory_available_bytes":None}


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.request=ExecutionRequest(profile_id="synthetic-fp32",configuration={"rounds":2,"seed":19})

    def wait(self,controller,id,state):
        deadline=time.monotonic()+12
        while time.monotonic()<deadline:
            job=controller.read(id)
            if job["state"]==state:
                return job
            time.sleep(.1)
        self.fail(controller.read(id))

    def test_profile_resolution_and_bounds(self):
        result=resolve(self.request,"fixture-check",self.root)
        self.assertEqual((result["rounds"],result["seed"],result["optimizer_steps_per_client_round"]),(2,19,0))
        for config in ({"rounds":0},{"seed":-1},{"clients":3}):
            with self.assertRaises(ValueError):
                resolve(ExecutionRequest(profile_id="synthetic-fp32",configuration=config),"fixture-check",self.root)
        with self.assertRaises(ValidationError):
            ExecutionRequest(profile_id="synthetic-fp32",configuration={"rounds":True})
        with self.assertRaises(ValueError):
            resolve(ExecutionRequest(profile_id="sft-fp32",configuration={"rounds":1}),"fixture-check",self.root)

    def test_atomic_job_write_retries_a_windows_sharing_conflict(self):
        path=self.root/"job.json"
        original_replace=Path.replace
        calls=[]
        def replace(source,target):
            calls.append(source)
            if len(calls)==1:
                error=PermissionError("sharing conflict")
                error.winerror=32
                raise error
            return original_replace(source,target)
        write(path,{"state":"running"})
        with patch.object(Path,"replace",replace):
            write(path,{"state":"completed"})
        self.assertEqual(len(calls),2)
        self.assertEqual(path.read_text(),'{"state": "completed"}\n')
        self.assertFalse(path.with_suffix(".tmp").exists())

    def test_actual_preflight_missing_assets_low_ram_and_blocked_launch(self):
        controller=Controller(EvidenceRepository(self.root))
        request=ExecutionRequest(profile_id="sft-fp32")
        with patch("api.execution_profiles.snapshot",return_value=self.root/"missing"), patch(
            "api.execution_profiles.psutil.virtual_memory"
        ) as memory:
            memory.return_value.available=1
            memory.return_value.total=10**10
            memory.return_value.percent=99
            report=controller.check(request,issue_token=True)
        self.assertFalse(report.ready)
        self.assertTrue(report.configuration_valid)
        self.assertFalse(report.assets_available)
        self.assertIn("Host RAM", " ".join(report.blocking_reasons))
        self.assertIn("Pinned model snapshot", " ".join(report.blocking_reasons))
        self.assertIsNone(report.token)
        with self.assertRaises(HTTPException) as blocked:
            controller.launch(Launch(**request.model_dump(),token="0"*32,confirm_actual=True))
        self.assertEqual(blocked.exception.status_code,409)

    def test_cancellation_failure_and_slot_release_with_controlled_process(self):
        starts=[]
        def spawn(_):
            starts.append(True)
            # A real bounded subprocess without any model or test-data writes.
            script="import time; time.sleep(8)" if len(starts)==1 else "import time; time.sleep(0.35); raise SystemExit(3)"
            return subprocess.Popen([sys.executable,"-B","-c",script])
        controller=Controller(EvidenceRepository(self.root),spawn=spawn)
        with patch("api.execution.inspect",return_value=(GOOD_HOST,[],[])), patch(
            "api.execution.psutil.virtual_memory"
        ) as memory:
            memory.return_value.available=10**10
            memory.return_value.percent=30
            preflight=controller.check(self.request,issue_token=True)
            second_token=controller.check(self.request,issue_token=True).token
            job=controller.launch(Launch(**self.request.model_dump(),token=preflight.token))
            self.assertEqual(job.state,"running")
            with self.assertRaises(HTTPException) as duplicate:
                controller.launch(Launch(**self.request.model_dump(),token=second_token))
            self.assertEqual(duplicate.exception.status_code,409)
            self.assertFalse(controller.check(self.request,issue_token=True).ready)
            controller.cancel(job.id)
            self.wait(controller,job.id,"cancelled")
            self.assertIsNone(controller.active_id)
            self.assertFalse(controller.telemetry(job.id).events)
            preflight=controller.check(self.request,issue_token=True)
            following=controller.launch(Launch(**self.request.model_dump(),token=preflight.token))
            failure=self.wait(controller,following.id,"failed")
            self.assertEqual(failure["failure_code"],"execution_failed")
            self.assertIsNone(failure.get("evidence_run_id"))
            self.assertFalse(controller.repo.overview().runs)
            self.assertTrue(controller.check(self.request).ready)

    def test_worker_restart_preserves_failure_record_and_releases_slot(self):
        controller=Controller(EvidenceRepository(self.root))
        job_id="studio-"+"a"*32
        directory=controller.meta(job_id)
        directory.mkdir(parents=True)
        process=subprocess.Popen([sys.executable,"-B","-c","import time; time.sleep(10)"])
        self.addCleanup(lambda: process.kill() if process.poll() is None else None)
        write(directory/"job.json",{
            "id":job_id,"profile_id":"synthetic-fp32","state":"running","source":"synthetic_simulation",
            "pid":process.pid,"created":psutil.Process(process.pid).create_time(),
        })
        recovered=Controller(EvidenceRepository(self.root))
        process.wait(timeout=8)
        self.assertEqual(recovered.read(job_id)["failure_code"],"controller_restarted")
        self.assertIsNone(recovered.active_id)

    def test_zero_exit_without_artifacts_is_not_registered(self):
        def spawn(directory):
            write(directory/"outcome.json",{"status":"completed"})
            return subprocess.Popen([sys.executable,"-B","-c","import time; time.sleep(.25)"])
        controller=Controller(EvidenceRepository(self.root),spawn=spawn)
        with patch("api.execution.inspect",return_value=(GOOD_HOST,[],[])), patch(
            "api.execution.psutil.virtual_memory"
        ) as memory:
            memory.return_value.available=10**10
            memory.return_value.percent=30
            ready=controller.check(self.request,issue_token=True)
            job=controller.launch(Launch(**self.request.model_dump(),token=ready.token))
            with self.assertRaises(HTTPException) as finished:
                controller.cancel(job.id)
            self.assertEqual(finished.exception.status_code,409)
            error=self.wait(controller,job.id,"failed")
        self.assertEqual(error["failure_code"],"evidence_rejected")
        self.assertFalse(controller.repo.overview().runs)


if __name__=="__main__":
    unittest.main()
