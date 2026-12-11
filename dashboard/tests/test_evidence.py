"""Read-only integration and mutation checks over isolated evidence copies."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from api.evidence import COMPARISON, LEDGER, RUNS, EvidenceRepository, source_for


REAL = Path(__file__).resolve().parents[2] / "member2_llm"


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shutil.copytree(REAL / RUNS, self.root / RUNS)
        self.repo = EvidenceRepository(self.root)

    def read(self, name, filename):
        return json.loads((self.root / RUNS / name / filename).read_text())

    def write(self, name, filename, doc):
        (self.root / RUNS / name / filename).write_text(json.dumps(doc))

    def mutate_final(self, name, callback):
        path = self.root / RUNS / name / "events.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        callback(events[-1])
        path.write_text("".join(json.dumps(event) + "\n" for event in events))
        summary = self.read(name, "summary.json")
        summary["latest_event"] = events[-1]
        self.write(name, "summary.json", summary)

    def test_real_artifact_discovery_and_adapters(self):
        evidence = EvidenceRepository(REAL).overview()
        self.assertFalse(evidence.issues)
        self.assertTrue(evidence.comparison)
        self.assertTrue(evidence.fixture)
        accepted = [run for run in evidence.runs if run.status == "completed" and run.source == "recorded_actual_model"]
        self.assertEqual(sum(run.steps for run in accepted), evidence.steps)
        self.assertTrue(all(run.adapter for run in accepted if run.approved))
        self.assertTrue(all(run.steps == 0 and run.adapter is None for run in evidence.runs
                            if run.config.training_method == "simulation"))
        failed = next(run for run in evidence.runs if run.status == "failed")
        self.assertFalse(any("diagnostic" in artifact.path for artifact in failed.artifacts))

    def test_payload_mutation_recalculates_comparison(self):
        for name, value in (("dpo-fp32", 8000), ("dpo-adaptive", 2000)):
            approved = self.read(name, "approved_metrics.json")
            approved.update(uplink_payload_bytes=value, fp32_equivalent_payload_bytes=8000)
            self.write(name, "approved_metrics.json", approved)
            self.mutate_final(name, lambda event: event["metrics"].update(
                transmitted_uplink_bytes=value, original_uplink_bytes=8000))
        result = self.repo.overview()
        self.assertFalse(result.issues)
        self.assertEqual((result.comparison.ratio, result.comparison.reduction), (4, 75))

    def test_discovery_topology_and_metrics_mutation(self):
        source, target = "dpo-fp32", "isolated-run"
        shutil.copytree(self.root / RUNS / source, self.root / RUNS / target)
        config = self.read(target, "resolved_config.json")
        roster = ["north", "south", "west"]
        weights = dict(zip(roster, (8, 13, 21)))
        config.update(run_id=target, expected_roster=roster, num_clients=3,
                      aggregation_weights=weights, assigned_examples=weights)
        self.write(target, "resolved_config.json", config)
        path = self.root / RUNS / target / "events.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        for raw in events:
            raw.update(run_id=target, clients_expected=3)
            raw["extensions"][LEDGER].update(aggregation_weights=weights, assigned_examples_by_client=weights)
        final = events[-1]
        final.update(clients_completed=3)
        final["metrics"]["validation_loss"] = 0.8125
        final["extensions"][LEDGER].update(processed_examples_by_client=dict.fromkeys(roster,1),
                                             recorded_optimizer_steps=3, round_optimizer_steps=3)
        final["extensions"][LEDGER]["held_out"]["evaluated_pairs"] = None
        path.write_text("".join(json.dumps(event)+"\n" for event in events))
        summary = self.read(target, "summary.json")
        summary.update(run_id=target, latest_event=final, clients_expected=3)
        summary["extensions"][LEDGER].update(recorded_optimizer_steps=3, expected_optimizer_steps=3)
        self.write(target, "summary.json", summary)
        evidence = self.repo.overview()
        self.assertFalse(evidence.issues)
        run = next(run for run in evidence.runs if run.id == target)
        self.assertEqual(run.config.expected_roster, roster)
        self.assertEqual(run.config.aggregation_weights, weights)
        self.assertEqual(run.events[-1].metrics.validation_loss, 0.8125)
        self.assertIsNone(run.events[-1].held_out.evaluated_pairs)
        self.assertEqual(run.steps, 3)
        self.assertEqual(evidence.completed, EvidenceRepository(REAL).overview().completed + 1)

    def test_contradiction_and_nonfinite_values_are_rejected(self):
        for update in (lambda raw: raw.update(clients_expected=99),
                       lambda raw: raw["metrics"].update(training_loss=float("nan"))):
            self.mutate_final("dpo-fp32", update)
            evidence = self.repo.overview()
            self.assertTrue(evidence.issues)
            self.assertNotIn("dpo-fp32", [run.id for run in evidence.runs])

    def test_comparison_index_disagreement_is_visible(self):
        target = self.root / COMPARISON
        target.parent.mkdir(parents=True)
        index = json.loads((REAL / COMPARISON).read_text())
        index["dpo_comparison"]["compression_ratio"] += 1
        target.write_text(json.dumps(index))
        evidence = self.repo.overview()
        self.assertIsNone(evidence.comparison)
        self.assertTrue(evidence.issues)

    def test_origin_classification_and_path_boundary(self):
        self.assertEqual(source_for({"data_source":"live"},{"origin_kind":"actual_model"}),"recorded_actual_model")
        self.assertEqual(source_for({"data_source":"synthetic"},{"origin_kind":"injected_fixture"}),"synthetic_simulation")
        self.assertEqual(source_for({"data_source":"synthetic"},{"origin_kind":"injected_fixture","controlled_privacy":True}),
                         "controlled_privacy_fixture")
        with self.assertRaises(ValueError): self.repo.path("../../arbitrary.json")


if __name__ == "__main__":
    unittest.main()
