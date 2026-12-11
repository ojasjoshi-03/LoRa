import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from api.evidence import EvidenceRepository
from api.inference import CHECKPOINTS, COMPARATIVE, EXPORTS, SOURCE, objectives, playground, validated_export

PROJECT = Path(__file__).resolve().parents[2]/"member2_llm"


class InferenceEvidenceTests(unittest.TestCase):
    def test_historical_preserves_unchanged_continuations(self):
        data=playground(EvidenceRepository(PROJECT))
        self.assertFalse(data.issues)
        self.assertFalse(data.live_available)
        historical=[row for row in data.studies if row.id.startswith("m6a-")]
        self.assertEqual(len(historical),2)
        for row in historical:
            self.assertEqual(row.source,SOURCE)
            self.assertEqual(row.responses[0].response,row.responses[2].response)
            self.assertEqual(row.responses[1].response,row.responses[3].response)
            self.assertIsNone(row.revision)
            self.assertIsNone(row.responses[0].generated_token_count)

    def test_both_exports_and_actual_counts(self):
        repository=EvidenceRepository(PROJECT)
        for id,(path,limit) in EXPORTS.items():
            with self.subTest(limit=limit):
                study,raw=validated_export(repository,id)
                self.assertEqual(raw,(PROJECT/path).read_bytes())
                self.assertEqual(study.generation.max_new_tokens,limit)
                self.assertEqual(len(study.responses),12)
                rows={(r.checkpoint_id,r.prompt_id):r.response for r in study.responses}
                def changed(a,b):
                    return sum(rows[a,p.id]!=rows[b,p.id] for p in study.prompts)
                self.assertEqual(changed("m2-sft","m7-sft"),0)
                self.assertEqual(changed("m2-sft","m7-dpo-fp32"),1 if limit==24 else 3)
                self.assertEqual(changed("m2-sft","m7-dpo-adaptive"),1 if limit==24 else 3)
                self.assertEqual(changed("m7-dpo-fp32","m7-dpo-adaptive"),0)
                self.assertEqual(len(study.reviews),0 if limit==24 else 6)
        self.assertEqual(playground(repository).studies[0].generation.max_new_tokens,96)

    def test_validation_rejects_corruption_and_missing_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            expected={}
            raw=json.loads((PROJECT/COMPARATIVE).read_bytes())
            for id,(label,folder,_) in CHECKPOINTS.items():
                weights=id.encode()
                expected[id]=(label,folder,hashlib.sha256(weights).hexdigest())
                path=root/"outputs/adapters"/folder/"adapter_model.safetensors"
                path.parent.mkdir(parents=True)
                path.write_bytes(weights)
            raw["checkpoints"]=[{"id":id,"label":label,"sha256":sha} for id,(label,_,sha) in expected.items()]
            path=root/COMPARATIVE
            path.parent.mkdir(parents=True)
            repo=EvidenceRepository(root)
            with patch("api.inference.CHECKPOINTS",expected):
                path.write_text(json.dumps(raw))
                self.assertEqual(len(validated_export(repo,"m8-checkpoints")[0].responses),12)
                first=raw["responses"][0]
                for field,change in [
                    ("source","synthetic_simulation"),
                    ("generation",{**raw["generation"],"max_new_tokens":96}),
                    ("generation",{**raw["generation"],"use_cache":False}),
                    ("template_sha256","f"*64),
                    ("prompts",[{**raw["prompts"][0],"input_sha256":"f"*64},*raw["prompts"][1:]]),
                    ("checkpoints",[{**raw["checkpoints"][0],"sha256":"f"*64},*raw["checkpoints"][1:]]),
                    ("responses",raw["responses"][:-1]),
                    ("responses",[first,*raw["responses"][:-1]]),
                    ("responses",[{**first,"response":False},*raw["responses"][1:]]),
                    ("responses",[{**first,"generated_token_count":25},*raw["responses"][1:]]),
                    ("responses",[{**first,"duration_seconds":float("inf")},*raw["responses"][1:]]),
                ]:
                    with self.subTest(field=field):
                        path.write_text(json.dumps({**raw,field:change}))
                        with self.assertRaises(ValueError):
                            validated_export(repo,"m8-checkpoints")

    def test_revised_text_cannot_inherit_reviewed_commentary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for _,(_,folder,_) in CHECKPOINTS.items():
                source=PROJECT/"outputs/adapters"/folder/"adapter_model.safetensors"
                target=root/"outputs/adapters"/folder/source.name
                target.parent.mkdir(parents=True)
                target.write_bytes(source.read_bytes())
            relative,_=EXPORTS["m8-checkpoints-96"]
            record=json.loads((PROJECT/relative).read_bytes())
            record["responses"][0]["response"]="Isolated changed response"
            path=root/relative
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(record))
            self.assertEqual(validated_export(EvidenceRepository(root),"m8-checkpoints-96")[0].reviews,[])

    def test_objective_matrix_keeps_crypto_gap(self):
        rows=objectives()
        self.assertEqual([row.id for row in rows],[1,2,3,4,5])
        self.assertEqual(rows[3].status,"partial")
