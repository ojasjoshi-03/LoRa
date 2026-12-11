"""Validated read-only response comparisons. This module never loads a model."""

import hashlib
import importlib.util
from pathlib import Path
from typing import Literal

from pydantic import Field, FiniteFloat

from .evidence import Contract, decode, require

_contract_path=Path(__file__).resolve().parents[2]/"member2_llm/cloud/m8_demo_contract.py"
_spec=importlib.util.spec_from_file_location("fedalign_m8_demo_contract",_contract_path)
_contract=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_contract)
CHECKPOINTS,DECODING,MODEL,PROMPTS,REVISION,SOURCE=(
    _contract.CHECKPOINTS,_contract.DECODING,_contract.MODEL,_contract.PROMPTS,_contract.REVISION,_contract.SOURCE,
)

HISTORICAL = "outputs/metrics/m6a_cpu_evaluation.json"
COMPARATIVE = "outputs/metrics/m8_comparative_inference.json"
LONG_COMPARATIVE = "outputs/metrics/m8_comparative_inference_96.json"
EXPORTS = {
    "m8-checkpoints": (COMPARATIVE, 24),
    "m8-checkpoints-96": (LONG_COMPARATIVE, 96),
}
PROMPT_INPUTS = {
    "notebook-reuse": (32, "41401fd71c372cccb3e682573b9e16cf5a9e94606e73ff240750aa18bf2b8bb9"),
    "bike-safety": (29, "1ae3a52dbc7b8747f8550552e2853aaf995506f8cf11a7d51a3480e84f51e1dd"),
    "unit-conversion": (35, "b9f1bf5462665723cb1126493610255362be97aae093c8b7caf95bbe1df913f0"),
}
TEMPLATE_SHA = "66291cf0045c2425a3a667cf3cbb7af2b11f09e025c02f97245323ab79119362"
REVIEWED_EXPORT_SHA = "ad49fb57846915509d3b561d684b70af8496a0f981ab27cbc8f0d050fce416fd"
CURATED_NOTES = {
    "notebook-reuse": "The DPO continuation brings in paper mache and scrapbooks. Both responses reach the generation limit. These examples do not establish better response quality.",
    "bike-safety": "The DPO continuation explicitly mentions pedestrians and crowded environments. Both outputs exceed the requested one-sentence format.",
    "unit-conversion": "The correct answer is 0.75 litres. M2 SFT gives 10.5 litres and this DPO checkpoint gives 525 litres. The change does not improve accuracy on this prompt.",
}


class Prompt(Contract):
    id: str
    text: str = Field(min_length=1,max_length=2048)
    input_token_count: int | None = Field(default=None,gt=0,le=128)
    input_sha256: str | None = Field(default=None,pattern=r"^[0-9a-f]{64}$")


class Checkpoint(Contract):
    id: str
    label: str
    sha256: str | None = Field(default=None,pattern=r"^[0-9a-f]{64}$")


class Response(Contract):
    checkpoint_id: str
    prompt_id: str
    response: str = Field(max_length=4096)
    generated_token_count: int | None = Field(default=None,gt=0,le=96)
    duration_seconds: FiniteFloat | None = Field(default=None,ge=0)


class Generation(Contract):
    do_sample: Literal[False]
    num_beams: Literal[1]
    max_new_tokens: int = Field(gt=0,le=96)
    use_cache: bool | None = None


class Review(Contract):
    prompt_id: str
    left: str
    right: str
    left_sha256: str
    right_sha256: str
    note: str


class Comparison(Contract):
    id: str
    label: str
    artifact: str
    schema_version: Literal[1]
    source: Literal["recorded_actual_inference"]
    model: Literal[MODEL]
    revision: str | None = None
    tokenizer_revision: str | None = None
    device: str = Field(min_length=1,max_length=64)
    dtype: Literal["float32"] | None = None
    generation: Generation
    prompt_format: str
    template_sha256: str | None = Field(default=None,pattern=r"^[0-9a-f]{64}$")
    prompts: list[Prompt] = Field(min_length=1,max_length=8)
    checkpoints: list[Checkpoint] = Field(min_length=2,max_length=4)
    responses: list[Response] = Field(min_length=2,max_length=32)
    artifact_sha256: str | None = None
    reviews: list[Review] = Field(default_factory=list)


class Playground(Contract):
    studies: list[Comparison]
    issues: list[str]
    live_available: Literal[False] = False
    live_reason: str = "Live generation is unavailable in the dashboard. Recorded comparisons are read-only."


class Objective(Contract):
    id: int
    title: str
    status: Literal["verified","partial","implemented","unsupported"]
    implementation: str
    evidence: str
    limitation: str
    section: Literal["federation","alignment","compression","privacy","experiments","evidence"]


def objectives():
    items=[Objective.model_validate(item) for item in decode(Path(__file__).with_name("m8_objectives.json").read_text(encoding="utf-8"))]
    require([item.id for item in items]==list(range(1,6)),"Invalid synopsis objective roster")
    return items


def historical(repo):
    data=repo.json(HISTORICAL)
    require(data["milestone"]=="M6-A" and data["model"]==MODEL and data["device"]=="cpu","Unexpected historical run")
    modes=set()
    comparisons=[]
    for run in data["runs"]:
        mode=run["mode"]
        require(mode in ("fp32","adaptive") and mode not in modes,"Unexpected historical mode")
        modes.add(mode)
        before,after=run["responses"]
        require((before["round"],after["round"])==(0,1),"Invalid evaluation rounds")
        require([row["round"] for row in run["evaluation"]]==[0,1]
                and all(row["run_id"]==run["run_id"] for row in run["evaluation"]),"Historical run mismatch")
        a,b=before["responses"],after["responses"]
        texts=[row["prompt"] for row in a]
        require(texts==[row["prompt"] for row in b] and len(set(texts))==len(texts),"Unmatched prompts")
        prompts=[Prompt(id=f"prompt-{i+1}",text=text) for i,text in enumerate(texts)]
        checkpoints=[Checkpoint(id="before",label="M2 SFT at round 0"),Checkpoint(id="after",label="M6-A global adapter at round 1")]
        responses=[Response(checkpoint_id=checkpoint.id,prompt_id=prompt.id,response=item["response"])
                   for checkpoint,rows in zip(checkpoints,(a,b)) for prompt,item in zip(prompts,rows)]
        generation=Generation.model_validate(data["generation"])
        require(generation.max_new_tokens<=24,"Unexpected historical generation limit")
        comparisons.append(Comparison(id=f"m6a-{mode}",label=f"M6-A SFT · {mode.upper()}",artifact=HISTORICAL,
                                      schema_version=1,source=SOURCE,model=MODEL,device=data["device"],
                                      generation=generation,
                                      prompt_format="Alpaca instruction / response",prompts=prompts,
                                      checkpoints=checkpoints,responses=responses))
    return comparisons


def validated_export(repo, id):
    artifact,limit=EXPORTS[id]
    path=repo.path(artifact)
    require(path.stat().st_size<=2*1024**2,"Inference export exceeds evidence size limit")
    original=path.read_bytes()
    raw=decode(original)
    artifact_sha=hashlib.sha256(original).hexdigest()
    study=Comparison.model_validate({**raw,"id":id,"label":f"M8 · {limit}-token budget","artifact":artifact,
                                     "artifact_sha256":artifact_sha,"reviews":[]})
    require(study.revision==study.tokenizer_revision==REVISION and study.dtype=="float32"
            and study.device=="Tesla T4" and study.prompt_format=="tinyllama_chat_template"
            and study.template_sha256==TEMPLATE_SHA
            and study.generation.model_dump()=={**DECODING,"max_new_tokens":limit},
            "Model, tokenizer, device, template or decoding configuration does not match the approved export")
    require({p.id:p.text for p in study.prompts}==PROMPTS and len(study.prompts)==len(PROMPTS)
            and {p.id:(p.input_token_count,p.input_sha256) for p in study.prompts}==PROMPT_INPUTS,
            "Prompt identity or input token hash mismatch")
    expected={(id,label,sha) for id,(label,_,sha) in CHECKPOINTS.items()}
    require({(c.id,c.label,c.sha256) for c in study.checkpoints}==expected
            and len(study.checkpoints)==len(expected),"Unexpected checkpoint set")
    for id,(_,folder,expected_sha) in CHECKPOINTS.items():
        with repo.path(f"outputs/adapters/{folder}/adapter_model.safetensors").open("rb") as stream:
            require(hashlib.file_digest(stream,"sha256").hexdigest()==expected_sha,f"Adapter checksum mismatch: {id}")
    pairs={(item.checkpoint_id,item.prompt_id) for item in study.responses}
    require(pairs=={(id,prompt) for id in CHECKPOINTS for prompt in PROMPTS}
            and len(study.responses)==len(pairs)
            and all(item.generated_token_count and item.generated_token_count<=study.generation.max_new_tokens
                    and item.duration_seconds is not None for item in study.responses),"Missing, duplicated or invalid generated response")
    if limit==96 and artifact_sha==REVIEWED_EXPORT_SHA:
        text_hash={(item.prompt_id,item.checkpoint_id): hashlib.sha256(item.response.encode("utf-8")).hexdigest()
                   for item in study.responses}
        for prompt_id,note in CURATED_NOTES.items():
            for right in ("m7-dpo-fp32","m7-dpo-adaptive"):
                study.reviews.append(Review(prompt_id=prompt_id,left="m2-sft",right=right,
                                           left_sha256=text_hash[prompt_id,"m2-sft"],
                                           right_sha256=text_hash[prompt_id,right],note=note))
    return study,original


def playground(repo):
    studies=[]
    issues=[]
    for id,(_,limit) in reversed(tuple(EXPORTS.items())):
        try:
            study,_=validated_export(repo,id)
            studies.append(study)
        except FileNotFoundError:
            issues.append(f"The {limit}-token inference export or one of its verified adapters is missing.")
        except (OSError,TypeError,ValueError,KeyError,AttributeError) as error:
            issues.append(f"The {limit}-token inference export failed validation: {str(error).splitlines()[0]}.")
    try:
        if repo.path(HISTORICAL).is_file():
            studies.extend(historical(repo))
    except (OSError,TypeError,ValueError,KeyError,AttributeError):
        issues.append("The historical SFT comparison failed validation.")
    return Playground(studies=studies,issues=issues)
