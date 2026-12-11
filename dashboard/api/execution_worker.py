"""Fixed worker entry point. User input reaches it only after API validation."""

import json
import os
import sys
from pathlib import Path

from .execution_profiles import MEMBER1, load_member1_management, load_member1_telemetry
from experiments.run_m7_experiment import EXTENSION, run_experiment, suppress_experimental_output, write_json
from experiments.replay_m6c2 import validate_experiment_event


def simulate(config):
    from federated.simulation import run_federated_simulation

    telemetry=load_member1_telemetry(MEMBER1)
    _,prepare=load_member1_management(MEMBER1)
    directory=prepare(config["output_dir"],config["run_id"])
    write_json(directory/"resolved_config.json", config)
    events=[]

    def emit(kind, round_number, row=None):
        completed=kind=="round_completed"
        clients=config["num_clients"]
        adaptive=config["transport"]=="adaptive_bundle"
        wire=row["uplink_payload_bytes"] if row else None
        sizes=[metric.get("uncompressed_flower_bytes") for metric in row["client_metrics"].values()] if row and adaptive else []
        equivalent=sum(sizes) if sizes and all(type(value) is int for value in sizes) else (wire if not adaptive else None)
        event=telemetry.build_round_event(
            run_id=config["run_id"],round_num=round_number,total_rounds=config["rounds"],clients_expected=clients,
            clients_completed=clients if completed else 0,clients_failed=0,
            event_type=kind,status="completed" if completed else "failed",data_source="synthetic",
            model=config["model"],training_method=config["training_method"],compression=config["transport"],
            original_uplink_bytes=equivalent,transmitted_uplink_bytes=wire)
        event["extensions"]={EXTENSION:{
            "origin_kind":"injected_fixture","assigned_examples_by_client":config["assigned_examples"],
            "aggregation_weights":config["aggregation_weights"],"held_out":{},
            "recorded_optimizer_steps":0,"round_optimizer_steps":0,
            "aggregation_max_abs_reference_error":row.get("reference_max_abs_error") if row else None,
        }}
        validate_experiment_event(telemetry,event,source="synthetic",extension=EXTENSION)
        telemetry.write_jsonl_event(directory/"events.jsonl",event)
        events.append(event)

    try:
        with suppress_experimental_output():
            run_federated_simulation(
                adapter_path=None,num_clients=config["num_clients"],num_rounds=config["rounds"],
                client_sample_counts=list(config["aggregation_weights"].values()),seed=config["seed"],
                use_adaptive_compression=config["transport"]=="adaptive_bundle",
                require_full_participation=True,audit_fp32=config["transport"]=="fp32",
                on_simulation_round=lambda row,_parameters:emit("round_completed",row["round"],row),
            )
        if len(events)!=config["rounds"]:
            raise RuntimeError("Simulation did not produce every required round.")
        status="completed"
    except Exception:
        emit("run_failed",0)
        status="failed"
    path=telemetry.write_run_summary(
        directory/"summary.json",run_id=config["run_id"],status=status,total_rounds=config["rounds"],
        clients_expected=config["num_clients"],events=events,
        error_message=None if status=="completed" else "Synthetic execution failed.")
    summary=json.loads(path.read_text(encoding="utf-8"))
    summary["extensions"]={EXTENSION:{
        "baseline_verified":False,"recorded_optimizer_steps":0,
        "verified_completed_rounds":[event["round"] for event in events if event["event_type"]=="round_completed"],
        "failure":None if status=="completed" else {"code":"execution_failed"},
    }}
    path.write_text(json.dumps(summary,allow_nan=False)+"\n",encoding="utf-8")
    return status


def main():
    metadata=Path(sys.argv[1])
    config=json.loads((metadata/"request.json").read_text(encoding="utf-8"))
    write_json(metadata/"worker.json",{"pid":os.getpid()})
    try:
        if config["training_method"]=="simulation":
            status=simulate(config)
        else:
            with suppress_experimental_output():
                status=run_experiment(config)["status"]
    except Exception:
        status="failed"
    write_json(metadata/"outcome.json",{"status":status})
    return int(status!="completed")


if __name__=="__main__":
    raise SystemExit(main())
