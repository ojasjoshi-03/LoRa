import { useEffect, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { Badge, Empty, number, SectionHead, Stat } from './components'
import { ArrowDown, GitBranch, Network } from 'lucide-react'
import { compute } from './services'
import type { MechanismCapabilities, MechanismName, MechanismRequests, MechanismResults, Observation } from './services'

const defaultVector='3, -4, 1, 2'
function scalar(text:string,min:number,max:number, label:string, integer=false){
  const n=Number(text)
  if(!text.trim()||!Number.isFinite(n)||n<min||n>max||(integer&&!Number.isInteger(n))) throw Error(label+' is outside its allowed range.')
  return n
}
function vector(text:string,weights=false){
  const parts=text.trim().split(/[\s,]+/)
  if(!text.trim()||parts.length>(weights?8:64))throw Error('Enter a bounded list of numeric values.')
  return parts.map(part=>scalar(part,weights?1:-10000,10000,weights?'Weight':'Vector value',weights))
}
function seed(text:string){return text.trim()?scalar(text,0,4294967295,'Seed',true):null}

function Workbench<K extends MechanismName>({name,title,description,defaults,fields,parse,render}:{
  name:K;title:string;description:string;defaults:Record<string,string>;
  fields:{key:string;label:string;multiline?:boolean;options?:[string,string][]}[]
  parse:(fields:Record<string,string>)=>MechanismRequests[K];render:(value:MechanismResults[K])=>ReactNode
}){
  const [values,setValues]=useState(defaults)
  const [result,setResult]=useState<MechanismResults[K]|null>(null)
  const [capabilities,setCapabilities]=useState<MechanismCapabilities|null>(null)
  const [problem,setProblem]=useState('')
  const [pending,setPending]=useState(false)
  useEffect(()=>{
    let mounted=true
    fetch('/api/mechanisms/capabilities').then(response=>{if(!response.ok)throw Error();return response.json()})
      .then(data=>{if(mounted)setCapabilities(data)}).catch(()=>{if(mounted)setProblem('Mechanism capability discovery is unavailable.')})
    return ()=>{mounted=false}
  },[])
  async function submit(event:FormEvent){
    event.preventDefault();setProblem('');setResult(null)
    try{
      const input=parse(values)
      setPending(true)
      setResult(await compute(name,input))
    }catch(error){setProblem(error instanceof Error?error.message:'Computation unavailable.')}
    finally{setPending(false)}
  }
  return <section className="panel"><SectionHead title={title} subtitle={description}><Badge>{name==='accounting'?'Mathematical illustration':'Synthetic input'}</Badge></SectionHead>
    <form onSubmit={submit} className="mechanism-form">
      <fieldset className="mechanism-fields" disabled={pending}>{fields.map(field=><label key={field.key}>{field.label}
        {field.options?<select aria-label={field.label} value={values[field.key]} onChange={e=>setValues({...values,[field.key]:e.target.value})}>{field.options.map(([value,label])=><option key={value} value={value}>{label}</option>)}</select>:
          field.multiline?<textarea aria-label={field.label} rows={3} value={values[field.key]} onChange={e=>setValues({...values,[field.key]:e.target.value})}/>:
            <input aria-label={field.label} value={values[field.key]} onChange={e=>setValues({...values,[field.key]:e.target.value})}/>}</label>)}</fieldset>
      <div className="interaction-toolbar"><button className="button primary" disabled={!capabilities?.[name]||pending}>{pending?'Computing…':name==='noise'?'Sample noise':'Compute'}</button>
        <button className="button" type="button" disabled={pending} onClick={()=>{setValues(defaults);setResult(null);setProblem('')}}>Reset</button>
        {!capabilities?.[name]&&<span className="muted">{capabilities?'Required local runtime unavailable.':'Checking mechanism capability…'}</span>}</div>
    </form>
    {problem&&<p className="validation" role="alert">{problem}</p>}
    {result?<div className="mechanism-result" aria-live="polite"><p className="muted">{result.implementation}</p>{render(result)}</div>:<Empty>Verified computation output appears here.</Empty>}
  </section>
}

function Heat({label,values,scale}:{label:string;values:number[];scale?:number}){
  const max=scale??Math.max(1,...values.map(Math.abs))
  return <div className="heatmap"><strong>{label}</strong><div className="heat-cells">{values.map((value,i)=><span key={i} title={number(value,7)} className={value<0?'negative':''}
    style={{'--strength':Math.min(100,Math.abs(value)/max*88)+'%'} as React.CSSProperties}>{number(value,3)}</span>)}</div></div>
}

const codecStages=[
  ['Original FP32 deltas','LoRA updates','Read the named FP32 tensors','Original tensor values','Provide a baseline and the inputs for norm ranking.'],
  ['Frobenius norms','Original FP32 values','Calculate the L2 norm across each tensor’s elements','One Frobenius norm per tensor','Measure relative update magnitude.'],
  ['Relative norm classification','Per-tensor norms','Compare each norm with the median','High tier at or above the median, low tier below it','Apply the selected transformation per tensor.'],
  ['High tier · INT8','At-or-above-median tensor','Quantize to signed INT8 using the recorded scale','INT8 values and scale','Reduce representation size while retaining tensor positions.'],
  ['Low tier · pruning + INT8','Below-median tensor','Prune by magnitude, then quantize retained positions','Pruning mask, scale and retained INT8 values','Use sparse representation for lower-magnitude updates.'],
  ['Serialize','Both tier representations','Pack tensors, masks, shapes and scales','Adaptive byte bundle','Make the update decodable and measurable on the transport boundary.'],
  ['Transport','Serialized update','Send adaptive bytes through the update interface','Received byte bundle','Measure actual serialized payload size.'],
  ['Decode and reconstruct','Received bundle','Decode, place retained values and dequantize','Reconstructed FP32 tensors','Recover the representation used by the aggregator.'],
] as const

function CodecPipeline({tier}:{tier?:string}){
  const [stage,setStage]=useState(2)
  const [,input,operation,output,purpose]=codecStages[stage]
  const block=(id:number)=><button className={'button '+((id===3&&tier==='INT8'||id===4&&tier==='Pruned_INT8')?'tier-selected':'')}
    aria-pressed={stage===id} onClick={()=>setStage(id)}>{codecStages[id][0]}</button>
  return <section className="panel codec-pipeline" aria-label="Adaptive compression pipeline">
    <SectionHead title="Adaptive compression pipeline" subtitle={tier?'The accent shows the selected tensor’s actual codec branch.':'Select a stage to inspect the codec flow.'}><Badge>Conceptual pipeline</Badge></SectionHead>
    <div className="codec-path">{block(0)}<ArrowDown size={15}/>{block(1)}<ArrowDown size={15}/>{block(2)}
      <GitBranch className="branch-marker" size={22}/><div className="codec-branches">{block(3)}{block(4)}</div>
      <Network className="branch-marker" size={20}/>{block(5)}<ArrowDown size={15}/>{block(6)}<ArrowDown size={15}/>{block(7)}</div>
    <dl className="stage-fields"><div><dt>Input</dt><dd>{input}</dd></div><div><dt>Operation</dt><dd>{operation}</dd></div>
      <div><dt>Output</dt><dd>{output}</dd></div><div><dt>Purpose</dt><dd>{purpose}</dd></div></dl>
  </section>
}

function TensorTrace({result}:{result:MechanismResults['compression']}){
  const [selected,setSelected]=useState('')
  const row=result.tensors.find(item=>item.name===selected)??result.tensors[0]
  return <><div className="inline-stats"><Stat label="FP32 serialized bytes" value={number(result.fp32_bytes)}/><Stat label="Adaptive serialized bytes" value={number(result.adaptive_bytes)}/><Stat label="Median Frobenius threshold" value={number(result.threshold)}/></div>
    <p className="muted">These measurements cover the entire synthetic bundle. The codec does not report per-tensor serialized sizes.</p>
    {row&&<article className="tensor-result">
      <label className="picker">Trace a tensor<select aria-label="Trace a tensor" value={row.name} onChange={event=>setSelected(event.target.value)}>
        {result.tensors.map(item=><option key={item.name} value={item.name}>{item.name} · {item.tier}</option>)}</select></label>
      <p className="muted" data-testid="tensor-trace">Norm {number(row.norm)} · scale {number(row.scale,8)} · sparsity {number(row.sparsity*100,2)}% · max reconstruction error {number(row.max_error,8)}</p>
      <div className="heat-grid"><Heat label="Original" values={row.original}/><Heat label="Pruned" values={row.pruned}/><Heat label="Quantized INT8" values={row.quantized}/><Heat label="Reconstructed" values={row.reconstructed}/></div>
      <details><summary>Trace this branch through the codec</summary><CodecPipeline tier={row.tier}/></details>
    </article>}
  </>
}

export function CompressionSandbox(){
  return <section className="source-region synthetic-region" aria-label="Interactive synthetic tensor workbench">
    <SectionHead title="Interactive synthetic tensor workbench" subtitle="The CPU codec runs on your synthetic tensors. Small inputs can have large relative header and metadata overhead."><Badge>Synthetic inputs · actual codec</Badge></SectionHead>
    <CodecPipeline/>
    <Workbench name="compression" title="Tensor sandbox" description="Enter one synthetic tensor per line. The CPU worker uses the existing adaptive codec." defaults={{tensors:'3, -4, 2, 1\n0.3, -0.02, 0.1, 0.01',sparsity:'0.5'}}
      fields={[{key:'tensors',label:'Synthetic tensors',multiline:true},{key:'sparsity',label:'Pruning fraction'}]}
      parse={fields=>{const tensors=fields.tensors.split('\n').filter(line=>line.trim()).map(line=>vector(line));if(tensors.length<2||tensors.length>6)throw Error('Enter two to six tensor rows.');return {tensors,sparsity:scalar(fields.sparsity,0,.999999,'Pruning fraction')}}}
      render={result=><TensorTrace result={result}/>}/>
  </section>
}

export function PrivacyWorkbench(){
  const [mode,setMode]=useState<MechanismName>('clipping')
  const modes=[['clipping','Clipping'],['noise','Gaussian noise'],['masking','Weighted masking'],['accounting','Conditional accounting']] as const
  return <>
    <div className="view-tabs" aria-label="Privacy mechanism">{modes.map(([id,label])=><button key={id} className="button" aria-pressed={id===mode} onClick={()=>setMode(id)}>{label}</button>)}</div>
    {mode==='clipping'&&<Workbench key={mode} name="clipping" title="Clipping workbench" description="Whole-update L2 clipping on a synthetic vector."
      defaults={{vector:defaultVector,bound:'2'}} fields={[{key:'vector',label:'Synthetic vector'},{key:'bound',label:'Clipping bound'}]}
      parse={f=>({vector:vector(f.vector),bound:scalar(f.bound,.000001,10000,'Clipping bound')})}
      render={r=><><div className="inline-stats"><Stat label="Original norm" value={number(r.original_norm)}/><Stat label="Clipped norm" value={number(r.clipped_norm)}/><Stat label="Scaling factor" value={number(r.scaling)}/></div>
        <div className="heat-grid"><Heat label="Original" values={r.original}/><Heat label="Clipped" values={r.transformed} scale={Math.max(1,...r.original.map(Math.abs))}/></div></>}/>}
    {mode==='noise'&&<Workbench key={mode} name="noise" title="Gaussian noise workbench" description="Leave the seed blank to resample. A small draw illustrates the mechanism."
      defaults={{vector:defaultVector,bound:'1',multiplier:'0.5',seed:''}} fields={[{key:'vector',label:'Synthetic vector'},{key:'bound',label:'Clipping bound for noise scale'},{key:'multiplier',label:'Noise multiplier'},{key:'seed',label:'Optional seed'}]}
      parse={f=>({vector:vector(f.vector),bound:scalar(f.bound,.000001,10000,'Bound'),multiplier:scalar(f.multiplier,.000001,10000,'Multiplier'),seed:seed(f.seed)})}
      render={r=><><div className="inline-stats"><Stat label="Expected deviation" value={number(r.expected_std)}/><Stat label="Sample mean" value={number(r.sample_mean)}/><Stat label="Sample deviation" value={number(r.sample_std)}/></div><div className="heat-grid"><Heat label="Original" values={r.original}/><Heat label="Sampled noise" values={r.noise}/><Heat label="Noise-added vector" values={r.transformed}/></div></>}/>}
    {mode==='masking'&&<Workbench key={mode} name="masking" title="Weighted masking workbench" description="Floating-point cancellation demonstrates numerical masking. Cryptographic security and exact cancellation are outside this demonstration."
      defaults={{clients:'1, 2, -1\n-2, 4, 1',weights:'2, 3',seed:'',enabled:'yes'}} fields={[{key:'clients',label:'Client vectors, one per line',multiline:true},{key:'weights',label:'Positive integer weights'},{key:'seed',label:'Optional seed'},{key:'enabled',label:'Apply masks',options:[['yes','Yes'],['no','No']]}]}
      parse={f=>{const clients=f.clients.split('\n').filter(line=>line.trim()).map(line=>vector(line));const weights=vector(f.weights,true);if(clients.length<2||clients.length!==weights.length||clients.some(v=>v.length!==clients[0].length))throw Error('Supply equally sized vectors and one weight per client.');return {clients,weights,seed:seed(f.seed),enabled:f.enabled==='yes'}}}
      render={r=><><Stat label="Cancellation error" value={r.cancellation_error.toExponential(4)}/><div className="heat-grid">{r.contributions.map((v,i)=><Heat key={i} label={'Transmitted contribution '+(i+1)} values={v}/>)}<Heat label="Weighted aggregate before" values={r.before}/><Heat label="Weighted aggregate after" values={r.after}/></div></>}/>}
    {mode==='accounting'&&<Workbench key={mode} name="accounting" title="Conditional ideal Gaussian accountant" description="Replace-one-client adjacency, fixed public weights and a full roster. These ideal bounds do not establish finite-precision DP."
      defaults={{weights:'2, 3',bound:'1',multiplier:'1',releases:'1',delta:'0.00001',observation:'trusted_aggregate'}}
      fields={[{key:'observation',label:'Release assumption',options:[['trusted_aggregate','Trusted aggregate release'],['individual_noisy_updates','Individually released noisy updates']]},{key:'weights',label:'Public client weights'},{key:'bound',label:'Clipping bound'},{key:'multiplier',label:'Noise multiplier'},{key:'releases',label:'Composition count'},{key:'delta',label:'Delta'}]}
      parse={f=>{const weights=vector(f.weights,true);if(weights.length<2)throw Error('Enter at least two weights.');return {weights,clipping_bound:scalar(f.bound,.000001,10000,'Bound'),noise_multiplier:scalar(f.multiplier,.000001,10000,'Multiplier'),releases:scalar(f.releases,1,100000,'Releases',true),delta:scalar(f.delta,Number.MIN_VALUE,1-Number.EPSILON,'Delta'),observation:f.observation as Observation}}}
      render={r=><div className="inline-stats"><Stat label="Sensitivity" value={number(r.sensitivity)}/><Stat label="Effective noise deviation" value={number(r.standard_deviation)}/><Stat label="Composed rho" value={number(r.composed_rho)}/><Stat label="Conditional epsilon" value={number(r.conditional_epsilon)}/></div>}/>}
  </>
}
