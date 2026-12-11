import { ArrowRight, BookOpen, Bike, Check, Download, FlaskConical, GitCompare, MessageSquareText, Ruler } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Badge, baselineFor, Empty, finalFor, number, runLink, SectionHead } from './components'
import type { Overview } from './contracts'
import { responseDiff, summarizeResponses } from './response-diff'

type Study={
  id:string; label:string; artifact:string; source:'recorded_actual_inference'; model:string; revision:string|null
  tokenizer_revision:string|null; device:string; dtype:string|null; prompt_format:string; template_sha256:string|null
  generation:{do_sample:boolean;num_beams:number;max_new_tokens:number;use_cache:boolean|null}
  artifact_sha256:string|null
  reviews:{prompt_id:string;left:string;right:string;left_sha256:string;right_sha256:string;note:string}[]
  prompts:{id:string;text:string;input_token_count:number|null;input_sha256:string|null}[]
  checkpoints:{id:string;label:string;sha256:string|null}[]
  responses:{checkpoint_id:string;prompt_id:string;response:string;generated_token_count:number|null;duration_seconds:number|null}[]
}
type Feed={studies:Study[];issues:string[];live_available:false;live_reason:string}
type Objective={id:number;title:string;status:string;implementation:string;evidence:string;limitation:string;section:string}

function useRecord<T>(path:string){
  const [data,setData]=useState<T>()
  const [error,setError]=useState(false)
  useEffect(()=>{
    const abort=new AbortController()
    fetch(path,{signal:abort.signal}).then(response=>{if(!response.ok)throw Error();return response.json()})
      .then(value=>setData(value)).catch(problem=>{if(problem.name!=='AbortError')setError(true)})
    return ()=>abort.abort()
  },[path])
  return {data,error}
}

const promptCards={
  'notebook-reuse':{label:'Notebook reuse',icon:BookOpen},
  'bike-safety':{label:'Bicycle safety',icon:Bike},
  'unit-conversion':{label:'Unit conversion',icon:Ruler},
}
const modes={before:'Before vs after',transport:'FP32 vs adaptive',advanced:'Advanced'} as const
type Mode=keyof typeof modes

function sha256(text:string){
  return crypto.subtle.digest('SHA-256',new TextEncoder().encode(text)).then(bytes=>
    Array.from(new Uint8Array(bytes),value=>value.toString(16).padStart(2,'0')).join(''))
}

function ResearchSummary({study,data}:{study:Study;data:Overview}){
  const counts=summarizeResponses(study.prompts,study.responses)
  return <div className="playground-metrics" aria-label="Research highlights">
    <div><span>M7 training · serialized uplink</span><strong data-testid="playground-reduction">{data.comparison?number(data.comparison.reduction,2)+'%':'Unavailable'}</strong><small>Adaptive payload reduction</small></div>
    <div><span>Selected inference · M2 vs DPO adaptive</span><strong data-testid="dpo-changed">{counts.dpoAdaptive?counts.dpoAdaptive.changed+'/'+counts.dpoAdaptive.total:'Unavailable'}</strong><small>Prompts with changed text</small></div>
    <div><span>Selected inference · DPO transports</span><strong data-testid="dpo-agreement">{counts.agreement?counts.agreement.equal+'/'+counts.agreement.total:'Unavailable'}</strong><small>FP32/adaptive exact text matches</small></div>
  </div>
}

function TrainingDetails({data}:{data:Overview}){
  const training=data.comparison
  const measured=training?[training.fp32_run,training.adaptive_run].map(id=>data.runs.find(run=>run.id===id)):[]
  const results=measured.map(run=>run?finalFor(run):undefined)
  const accuracy=results[0]?.metrics.preference_accuracy
  const pairs=results[0]?.held_out.evaluated_pairs
  const matchedAccuracy=accuracy!=null&&pairs!=null&&results.length===2&&results.every(row=>
    row?.metrics.preference_accuracy===accuracy&&row?.held_out.evaluated_pairs===pairs)
  const lossIncreased=measured.length===2&&measured.every(run=>{
    if(!run)return false
    const before=baselineFor(run)?.metrics.validation_loss,after=finalFor(run)?.metrics.validation_loss
    return before!=null&&after!=null&&after>before
  })
  return <details className="comparison-context"><summary>Training payloads and held-out evaluation</summary>
      {training?<><dl className="definitions">
        <div><dt>FP32 serialized bytes</dt><dd><a href={runLink(training.fp32_run)}>{number(training.fp32_bytes)}</a></dd></div>
        <div><dt>Adaptive serialized bytes</dt><dd><a href={runLink(training.adaptive_run)}>{number(training.adaptive_bytes)}</a></dd></div>
        <div><dt>Bytes saved</dt><dd>{number(training.fp32_bytes-training.adaptive_bytes)}</dd></div>
        <div><dt>Compression ratio</dt><dd>{number(training.ratio,5)}×</dd></div>
        <div><dt>Held-out strict preferences</dt><dd>{matchedAccuracy?number(accuracy*pairs,0)+'/'+pairs+' in both runs':'Unavailable'}</dd></div>
      </dl>{lossIncreased&&<p>Held-out DPO loss increased in both training runs.</p>}</>:<Empty>Matched training evidence is unavailable.</Empty>}
    </details>
}

function RecordedStudy({study,data}:{study:Study;data:Overview}){
  const isM8=study.checkpoints.some(cp=>cp.id==='m7-dpo-adaptive')
  const [promptId,setPrompt]=useState(study.prompts.find(row=>row.id==='notebook-reuse')?.id??study.prompts[0].id)
  const [mode,setMode]=useState<Mode>('before')
  const [customLeft,setLeft]=useState(study.checkpoints[0].id)
  const [customRight,setRight]=useState(study.checkpoints[1].id)
  const [verifiedReview,setVerifiedReview]=useState<string>()
  const prompt=study.prompts.find(item=>item.id===promptId)!
  const ids=mode==='advanced'?[customLeft,customRight]:isM8?
    [mode==='transport'?'m7-dpo-fp32':'m2-sft','m7-dpo-adaptive']:[study.checkpoints[0].id,study.checkpoints[1].id]
  const roles=mode==='advanced'?['Selected model A','Selected model B']:mode==='transport'?
    ['FP32 update transport','Adaptive update transport']:isM8?
      ['Before federated alignment','After federated alignment']:['Before the recorded round','After the recorded round']
  const [leftId,rightId]=ids
  const first=study.responses.find(row=>row.checkpoint_id===leftId&&row.prompt_id===promptId)
  const second=study.responses.find(row=>row.checkpoint_id===rightId&&row.prompt_id===promptId)
  const equal=first!=null&&second!=null&&first.response===second.response
  const leftText=first?.response,rightText=second?.response
  const segments=useMemo(()=>leftText!==undefined&&rightText!==undefined?responseDiff(leftText,rightText):null,[leftText,rightText])
  const review=mode==='before'?study.reviews?.find(row=>row.prompt_id===promptId&&row.left===leftId&&row.right===rightId):undefined
  const reviewKey=review&&leftText!==undefined&&rightText!==undefined?
    JSON.stringify([study.id,mode,promptId,leftText,rightText,review.left_sha256,review.right_sha256]):undefined
  useEffect(()=>{
    let current=true
    if(reviewKey&&review&&leftText!==undefined&&rightText!==undefined&&crypto.subtle){
      Promise.all([sha256(leftText),sha256(rightText)]).then(([left,right])=>{
        if(current&&left===review.left_sha256&&right===review.right_sha256)setVerifiedReview(reviewKey)
      }).catch(()=>{})
    }
    return ()=>{current=false}
  },[reviewKey,review,leftText,rightText])
  return <>
    <ResearchSummary study={study} data={data}/>
    <div className="prompt-section"><h3>Choose a demonstration prompt</h3>
      <div className="demo-prompts" aria-label="Recorded prompts">{study.prompts.map((row,i)=>{
        const card=promptCards[row.id as keyof typeof promptCards]
        const Icon=card?.icon??MessageSquareText
        return <button key={row.id} type="button" aria-pressed={row.id===promptId} onClick={()=>setPrompt(row.id)}>
          <Icon size={20}/><span>{card?.label??'Prompt '+(i+1)}</span>
        </button>
      })}</div>
    </div>
    <div className="demo-question"><MessageSquareText size={21}/><div><span>Recorded prompt</span><p>{prompt.text}</p></div></div>
    <div className="demo-modes" aria-label="Comparison mode">{(Object.keys(modes) as Mode[]).filter(value=>value!=='transport'||isM8).map(value=>
      <button key={value} className="button" aria-pressed={mode===value} onClick={()=>setMode(value)}>{modes[value]}</button>)}</div>
    <div className="demo-responses">{ids.map((id,index)=>{
      const result=index===0?first:second
      const checkpoint=study.checkpoints.find(row=>row.id===id)!
      const marked=segments?.[index]
      return <article className={'demo-response '+(index?'response-accent':'')} key={index}>
        <header><span className="response-role">{roles[index]}</span>
          {mode==='advanced'?<label className="picker">{index===0?'Checkpoint A':'Checkpoint B'}
            <select aria-label={index===0?'Checkpoint A':'Checkpoint B'} value={id} onChange={event=>(index===0?setLeft:setRight)(event.target.value)}>
              {study.checkpoints.map(row=><option key={row.id} value={row.id} disabled={row.id===(index===0?rightId:leftId)}>{row.label}</option>)}
            </select></label>:<h3>{checkpoint.label}</h3>}
          <small>{study.model.split('/').at(-1)}</small>
        </header>
        <div className="response-text" data-testid="recorded-response">{!result?<span className="muted">No response recorded</span>:
          result.response===''?<span className="muted">Empty decoded response</span>:
          marked?.map((part,i)=>!part.changed?<span key={i}>{part.text}</span>:index===0?<del key={i}>{part.text}</del>:<ins key={i}>{part.text}</ins>)??result.response}</div>
        <footer><span>{result?.generated_token_count==null?'Token count unavailable':result.generated_token_count+' tokens'} · limit {study.generation.max_new_tokens}</span>
          {result?.generated_token_count===study.generation.max_new_tokens&&<Badge>Limit reached</Badge>}</footer>
        <details><summary>Checkpoint provenance</summary><p className="mono">SHA-256 {checkpoint.sha256??'Unavailable'}</p>
          <p>Inference duration {result?.duration_seconds==null?'Unavailable':number(result.duration_seconds,3)+' s'}</p></details>
      </article>
    })}</div>
    <section className={'demo-result '+(equal?'exact-result':'')} aria-live="polite">
      {equal?<><Check size={21}/><div><strong>Exact match</strong><p>These two recorded responses match exactly.</p></div></>:
        <><GitCompare size={21}/><div><strong>{segments?'Generated text differs':'Comparison unavailable'}</strong>
          {segments&&<p><del>Left-only text</del> and <ins>right-only text</ins> show the changes.</p>}</div></>}
    </section>
    <div className="demo-interpretation"><h3>What this example shows</h3>
      <p>{reviewKey&&verifiedReview===reviewKey?review?.note:equal?'The two checkpoints produce the same decoded text for this prompt and generation budget.':segments?'The checkpoints produce different decoded text for this prompt and generation budget.':'Both approved responses are required for interpretation.'}</p>
      {isM8&&<small>Both DPO runs started from Original M2 SFT. M7 federated SFT is a separate run.</small>}
    </div>
    <TrainingDetails data={data}/>
    <details><summary>Generation provenance</summary><dl className="definitions">
      {Object.entries({Model:study.model,'Model revision':study.revision,'Tokenizer revision':study.tokenizer_revision,Device:study.device,
        Precision:study.dtype,'Prompt format':study.prompt_format,'Template SHA-256':study.template_sha256,'Input SHA-256':prompt.input_sha256,
        'Input tokens':prompt.input_token_count,'Sampling':study.generation.do_sample?'On':'Off','Beams':study.generation.num_beams,
        'Use cache':study.generation.use_cache,'Token limit':study.generation.max_new_tokens,Artifact:study.artifact,
        'Artifact SHA-256':study.artifact_sha256}).map(([key,val])=><div key={key}><dt>{key}</dt><dd>{val==null?'Unavailable':String(val)}</dd></div>)}
    </dl>{isM8&&<a className="text-link" href={'/api/inference/'+study.id+'/download'}><Download size={15}/> Download approved export</a>}</details>
  </>
}

export function Playground({data:overview}:{data:Overview}){
  const {data,error}=useRecord<Feed>('/api/inference')
  const [choice,setChoice]=useState('')
  const chosen=data?.studies.find(study=>study.id===choice)??data?.studies.find(study=>study.id==='m8-checkpoints-96')??data?.studies[0]
  return <section className="panel playground research-playground"><SectionHead title="Alignment Playground" subtitle="Explore how federated alignment changes model behaviour."/>
    {error?<Empty>Inference evidence service unavailable.</Empty>:!data?<Empty>Loading recorded comparisons…</Empty>:<>
      <div className="demo-toolbar"><Badge>Recorded actual inference</Badge>
        {chosen&&<label className="picker">Generation experiment<select aria-label="Comparison" value={chosen.id} onChange={event=>setChoice(event.target.value)}>
          {data.studies.map(study=><option key={study.id} value={study.id}>{study.label}</option>)}</select></label>}</div>
      {data.issues.map(issue=><p key={issue} className="validation" role="alert">{issue}</p>)}
      {chosen?<RecordedStudy key={chosen.id} study={chosen} data={overview}/>:<Empty>No approved response comparison is available.</Empty>}
      <div className="demo-limits"><strong>Scientific limitations</strong><p>{data.live_reason} Some responses are incomplete or factually incorrect. Changed text does not establish improved accuracy or generalization. Exact agreement does not establish statistical equivalence. Serialized payload size measures bytes at the transport boundary.</p></div>
    </>}
  </section>
}

export function InferenceEvidence(){
  const {data,error}=useRecord<Feed>('/api/inference')
  const exports=data?.studies.filter(study=>study.artifact_sha256)??[]
  return <section className="panel"><SectionHead title="Recorded inference evidence" subtitle="Read-only model response exports with no additional optimizer steps."/>
    {error?<Empty>Inference evidence service unavailable.</Empty>:!data?<Empty>Loading validated exports…</Empty>:<>
      {data.issues.map(issue=><p key={issue} className="validation">{issue}</p>)}
      {exports.map(study=><details key={study.id}><summary>{study.label} · {study.responses.length} responses</summary>
        <p className="mono">{study.artifact}</p><p className="mono">SHA-256 {study.artifact_sha256}</p>
        <p>{study.device} · {study.dtype} · {study.prompt_format}</p>
        <a className="button" href={'/api/inference/'+study.id+'/download'}><Download size={15}/> Download approved export</a>
      </details>)}
      {!exports.length&&<Empty>No approved M8 exports are available.</Empty>}
      <p><a href="#alignment/playground" className="text-link">Open Alignment Playground <ArrowRight size={15}/></a></p>
    </>}
  </section>
}

export function SynopsisObjectives(){
  const {data,error}=useRecord<Objective[]>('/api/objectives')
  return <section className="panel"><SectionHead title="Synopsis objectives" subtitle="Implementation, experimental evidence and remaining gaps"/>
    {error?<Empty>Objective acceptance metadata unavailable.</Empty>:!data?<Empty>Loading synopsis objectives…</Empty>:
      <div className="objective-list">{data.map(item=><details key={item.id}><summary>
        <span>{item.title}</span><Badge tone={item.status==='verified'?'completed':'neutral'}>{item.status==='partial'?'Partial':item.status==='verified'?'Verified in scope':item.status}</Badge>
      </summary><p>{item.implementation}</p><p>{item.evidence}</p><p className="muted">{item.limitation}</p>
        <a className="text-link" href={'#'+item.section}>Open evidence view <ArrowRight size={14}/></a></details>)}</div>}
  </section>
}

export function PlaygroundLink(){return <a className="button" href="#alignment/playground"><MessageSquareText size={16}/> Compare model responses <ArrowRight size={15}/></a>}

export function InferenceFinding(){
  const {data}=useRecord<Feed>('/api/inference')
  const study=data?.studies.find(item=>item.id==='m8-checkpoints-96')
  const summary=study?summarizeResponses(study.prompts,study.responses):null
  return summary?.agreement&&summary.dpoAdaptive?<p className="muted" data-testid="command-inference-finding">In the selected recorded demonstration, DPO adaptive changed text on {summary.dpoAdaptive.changed}/{summary.dpoAdaptive.total} prompts against M2 SFT. FP32 and adaptive DPO agreed exactly on {summary.agreement.equal}/{summary.agreement.total} prompts.</p>:null
}
