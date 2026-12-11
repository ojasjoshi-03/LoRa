import { ArrowLeft, ArrowRight, Pause, Play, RotateCcw } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Operations } from './operations'
import { InferenceEvidence } from './playground'
import type { Event, Overview, Resources, Run } from './contracts'
import { Artifacts, Badge, bytes, Empty, finalFor, Intro, number, runLink, RunPicker, RunTable, SectionHead, sourceLabels, Stat, titleFor } from './components'

type Selection={runs:Run[];selected?:Run;select:(id:string)=>void;data:Overview;presentation:boolean;refreshEvidence:()=>void}

function eventLabel(event:Event){return event.event_type.replaceAll('_',' ')}
function EventDetails({event}:{event:Event}){
  return <div className="event-details"><Badge tone={event.status}>{event.status}</Badge>
    <div className="inline-stats"><Stat label="Round" value={number(event.round)}/><Stat label="Completed clients" value={number(event.clients_completed)}/>
      <Stat label="Validated steps" value={number(event.recorded_optimizer_steps)}/><Stat label="Held-out loss" value={number(event.metrics.validation_loss)}/>
      <Stat label="Training loss" value={number(event.metrics.training_loss)}/><Stat label="Serialized uplink" value={bytes(event.metrics.transmitted_uplink_bytes)}/>
      <Stat label="Recorded duration" value={event.metrics.elapsed_seconds==null?'Unavailable':number(event.metrics.elapsed_seconds)+' s'}/></div>
  </div>
}

function Replay({run}:{run:Run}){
  const [position,setPosition]=useState(0)
  const [playing,setPlaying]=useState(false)
  const [speed,setSpeed]=useState(1)
  const events=run.events
  const chosen=events[position]
  useEffect(()=>{
    if(!playing||position>=events.length-1)return
    const timer=window.setTimeout(()=>{const next=position+1;setPosition(next);if(next===events.length-1)setPlaying(false)},1200/speed)
    return ()=>window.clearTimeout(timer)
  },[playing,position,speed,events.length])
  const jump=(next:number)=>{setPosition(next);setPlaying(false)}
  return <><section className="panel"><SectionHead title="Recorded replay" subtitle="Playback speed controls visualization. Only exported events appear in the timeline."><Badge>{sourceLabels[run.source]}</Badge></SectionHead>
    {chosen?<><div className="interaction-toolbar">
      <button className="icon-button" aria-label="Previous event" disabled={!position} onClick={()=>jump(position-1)}><ArrowLeft size={16}/></button>
      <button className="button primary" disabled={events.length<2} onClick={()=>{if(position===events.length-1)setPosition(0);setPlaying(!playing)}}>{playing?<Pause size={15}/>:<Play size={15}/>} {playing?'Pause':'Play'}</button>
      <button className="icon-button" aria-label="Next event" disabled={position===events.length-1} onClick={()=>jump(position+1)}><ArrowRight size={16}/></button>
      <button className="button" onClick={()=>jump(0)}><RotateCcw size={15}/> Reset</button>
      <label className="picker">Playback speed<select value={speed} onChange={e=>setSpeed(Number(e.target.value))}>{[.5,1,2,4].map(rate=><option key={rate} value={rate}>{rate}×</option>)}</select></label></div>
      <div className="step-strip" aria-label="Recorded timeline">{events.map((event,index)=><button className="button" key={index} aria-pressed={index===position} onClick={()=>jump(index)}>{eventLabel(event)} · {event.round}</button>)}</div>
      <EventDetails event={chosen}/>
      {run.failure_code&&<p role="status">Recorded failure <span className="mono">{run.failure_code}</span></p>}</>:<Empty>No recorded events for this attempt.</Empty>}
      <a className="text-link" href={runLink(run.id)}>Open provenance <ArrowRight size={15}/></a>
    </section><details className="panel research-details"><summary>Replay configuration</summary>
      <ConfigReadout run={run}/></details></>
}

function ConfigReadout({run}:{run:Run}){
  const c=run.config
  return <dl className="definitions">{[['Model',c.model],['Dataset',c.dataset],['Training method',c.training_method],
    ['Transport',c.transport],['Learning rate',c.learning_rate],['Seed',c.seed],['Beta',c.beta],
    ['Max sequence length',c.max_sequence_length],['Round budget',c.rounds],['Expected roster',c.expected_roster.join(', ')]].map(([name,value])=><div key={name}><dt>{name}</dt><dd className="mono">{value??'Unavailable'}</dd></div>)}</dl>
}

function Host(){
  const [resource,setResource]=useState<Resources|null>(null)
  const [message,setMessage]=useState('')
  async function inspect(){
    setMessage('Inspecting this host…')
    try { const result=await fetch('/api/resources'); if(!result.ok) throw Error(); setResource(await result.json());setMessage('Local system inspection') }
    catch {setResource(null);setMessage('Local resource inspection is unavailable.')}
  }
  return <section className="panel"><SectionHead title="Local resources" subtitle="Current host inspection is separate from archived Colab measurements."><button className="button" onClick={inspect}>Inspect host</button></SectionHead><p role="status" className="muted">{message||'Inspect the machine running the local API.'}</p>
    {resource&&<div className="inline-stats"><Stat label="Logical CPUs" value={number(resource.logical_cpus)}/><Stat label="Available RAM" value={bytes(resource.memory_available_bytes)}/><Stat label="Total RAM" value={bytes(resource.memory_total_bytes)}/><Stat label="GPU utilization" value={resource.gpu_utilization_percent==null?'Unavailable':number(resource.gpu_utilization_percent)+'%'}/></div>}</section>
}

export function Studio({runs,selected,select,refreshEvidence}:Selection){
  const [view,setView]=useState('Recorded replay')
  return <><Intro title="Experiment Studio">Replay verified events, exercise the Flower transport, or preflight the guarded local CPU runner.</Intro>
    <div className="view-tabs">{['Recorded replay','Lightweight execution','Actual-model execution'].map(name=><button key={name} className="button" aria-pressed={name===view} onClick={()=>setView(name)}>{name}</button>)}</div>
    {view==='Recorded replay'?<><RunPicker runs={runs} selected={selected} select={select}/>
      {selected?<Replay key={selected.id} run={selected}/>:<Empty>No approved replay is available.</Empty>}</>:
      <Operations key={view} mode={view==='Lightweight execution'?'lightweight':'actual_model'} onRegistered={refreshEvidence}/>}
    <Host/></>
}

function Hash({name,value}:{name:string;value?:string|null}){
  const [feedback,setFeedback]=useState('')
  return <div><dt>{name}</dt><dd className="hash-value"><code>{value??'Unavailable'}</code>
    {value&&<button className="button" onClick={()=>{navigator.clipboard.writeText(value).then(()=>setFeedback('Copied')).catch(()=>setFeedback('Select the hash to copy'))}}>Copy</button>}
    {feedback&&<small role="status">{feedback}</small>}</dd></div>
}

export function Vault({data,runs,selected,select,presentation}:Selection){
  const [query,setQuery]=useState('')
  const [status,setStatus]=useState('')
  const [source,setSource]=useState('')
  const visible=runs.filter(run=>(!status||run.status===status)&&(!source||run.source===source)&&
    [run.id,titleFor(run),run.config.model,run.config.dataset].join(' ').toLowerCase().includes(query.trim().toLowerCase()))
  const active=visible.find(run=>run.id===selected?.id)??visible[0]
  const latest=active?finalFor(active):undefined
  return <><Intro title="Evidence Vault">Trace measured values to their recorded runs, configurations and approved artifacts.</Intro>
    <InferenceEvidence/>
    <section className="panel"><SectionHead title="Experiment registry" subtitle={number(visible.length)+' matching runs'}/>
      <div className="interaction-toolbar"><label className="picker">Search runs<input type="search" value={query} onChange={e=>setQuery(e.target.value)}/></label>
        <label className="picker">Status<select aria-label="Status" value={status} onChange={e=>setStatus(e.target.value)}><option value="">All statuses</option><option value="completed">Completed</option><option value="failed">Failed</option></select></label>
        <label className="picker">Source<select aria-label="Source" value={source} onChange={e=>setSource(e.target.value)}><option value="">All sources</option>{[...new Set(runs.map(run=>run.source))].map(id=><option key={id} value={id}>{sourceLabels[id]}</option>)}</select></label>
      </div><RunTable runs={visible}/></section>
    <section className="panel"><SectionHead title="Approved evidence"><RunPicker runs={visible} selected={active} select={select}/></SectionHead>
      {active?<><div className="vault-meta"><Badge>{sourceLabels[active.source]}</Badge><Badge tone={active.status}>{active.status}</Badge>
        <span>{number(active.steps)} validated optimizer steps</span><span>{active.baseline_verified?'Baseline verified':'Baseline unavailable'}</span></div>
        {latest&&<div className="inline-stats"><Stat label="Held-out loss" value={number(latest.metrics.validation_loss)}/><Stat label="Serialized uplink" value={bytes(latest.metrics.transmitted_uplink_bytes)}/></div>}
        {active.failure_code&&<p>Recorded failure <code>{active.failure_code}</code></p>}
        <p className="muted">{data.issues.length?number(data.issues.length)+' repository validation issues. Rejected artifacts are excluded.':'No repository validation issues reported.'}</p>
        <div className="interaction-toolbar"><a className="text-link" href={'#experiments/'+encodeURIComponent(active.id)}>Replay events <ArrowRight size={14}/></a>
          <a className="text-link" href={'#federation/'+encodeURIComponent(active.id)}>Inspect federation <ArrowRight size={14}/></a></div>
        <details open={!presentation}><summary>Artifact provenance and downloads</summary><Artifacts run={active}/></details>
        <details><summary>Revisions and identities</summary><dl className="definitions">
          <Hash key={active.id+'model'} name="Model revision" value={active.config.model_revision}/>
          <Hash key={active.id+'dataset'} name="Dataset revision" value={active.config.dataset_revision}/>
          <Hash key={active.id+'initial'} name="Initial adapter" value={active.config.initial_adapter?.sha256}/>
          <Hash key={active.id+'adapter'} name="Output adapter" value={active.adapter?.sha256}/>
          <Hash key={active.id+'reference'} name="Reference adapter" value={active.config.reference_sha256}/>
          <Hash key={active.id+'token'} name="Reference scores digest" value={active.approved?.reference_sha256}/>
        </dl></details>
        <details><summary>Configuration and recorded environment</summary><ConfigReadout run={active}/>
          <dl className="definitions">{Object.entries(active.approved?.environment??{}).map(([key,value])=><div key={key}><dt>{key}</dt><dd>{value??'Unavailable'}</dd></div>)}</dl>
          <p className="muted">Recorded peak CUDA allocation {bytes(active.approved?.peak_cuda_allocated_bytes)}</p></details>
        <details><summary>Recorded events</summary>{active.events.map((event,i)=><div key={i}><strong>{eventLabel(event)}</strong><EventDetails event={event}/></div>)}</details>
      </>:<Empty>No matching approved artifacts are available.</Empty>}</section></>
}
