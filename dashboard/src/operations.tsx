import { useEffect, useState } from 'react'
import { ArrowUpRight, Play, ShieldCheck, Square } from 'lucide-react'
import { Badge, bytes, Empty, number, runLink, SectionHead, Stat } from './components'
import { execution } from './services'
import type { ExecutionProfile, JobStatus, JobTelemetry, Preflight } from './services'
import type { Event } from './contracts'

const active = (job?:JobStatus|null) => job!=null && ['starting','running','cancellation_requested'].includes(job.state)
function mergeJob(previous:JobStatus|null,next:JobStatus){
  if(previous?.id===next.id&&
      ((!active(previous)&&active(next))||(previous.state==='cancellation_requested'&&next.state==='running')))return previous
  return next
}
const describe = (value:unknown) => value==null?'Unavailable':Array.isArray(value)?value.join(', '):typeof value==='object'?JSON.stringify(value):String(value)
const labels = ['model','model_revision','dataset','dataset_revision','transport','device','num_clients','rounds',
  'optimizer_steps_per_client_round','learning_rate','seed','beta','dp_enabled','masking_enabled']

export function Operations({mode,onRegistered}:{mode:'lightweight'|'actual_model';onRegistered:()=>void}){
  const [profiles,setProfiles]=useState<ExecutionProfile[]>([])
  const [profileId,setProfile]=useState('')
  const [draft,setDraft]=useState<Record<string,string>>({})
  const [checked,setChecked]=useState<Preflight>()
  const [confirmed,setConfirmed]=useState(false)
  const [job,setJob]=useState<JobStatus|null>(null)
  const [history,setHistory]=useState<JobStatus[]>([])
  const [events,setEvents]=useState<Event[]>([])
  const [busy,setBusy]=useState(false)
  const [problem,setProblem]=useState('')
  const [registered,setRegistered]=useState('')
  const [cancelling,setCancelling]=useState(false)
  const [cancelFeedback,setCancelFeedback]=useState('')
  const actual=mode==='actual_model'
  const selected=profiles.find(item=>item.id===profileId)
  const checklist=checked??selected?.preflight

  useEffect(()=>{
    let current=true
    execution<ExecutionProfile[]>('/profiles').then(list=>{
      if(!current)return
      const found=list.filter(item=>item.mode===mode)
      setProfiles(found)
      if(found.length) choose(found[0])
    }).catch(error=>{if(current)setProblem(error.message)})
    const last=sessionStorage.getItem('fedalign.job.'+mode)
    if(last)execution<JobStatus>('/jobs/'+encodeURIComponent(last)).then(value=>{if(current)setJob(value)}).catch(()=>{})
    execution<JobStatus[]>('/jobs').then(list=>{
      if(current)setHistory(list.filter(value=>value.profile_id.startsWith('synthetic')!==(mode==='actual_model')))
    }).catch(()=>{})
    return ()=>{current=false}
  },[mode])

  useEffect(()=>{
    if(!job?.id)return
    let current=true
    let timer:number|undefined
    const id=job.id
    async function poll(){
      try{
        const [next,stream]=await Promise.all([
          execution<JobStatus>('/jobs/'+encodeURIComponent(id)),
          execution<JobTelemetry>('/jobs/'+encodeURIComponent(id)+'/telemetry'),
        ])
        if(!current)return
        setJob(previous=>mergeJob(previous,next))
        setEvents(stream.events)
        setHistory(previous=>[next,...previous.filter(item=>item.id!==next.id)])
        if(active(next))timer=window.setTimeout(poll,850)
        else if(next.evidence_run_id) {
          const approved=await execution<{evidence_run_id:string}>('/jobs/'+encodeURIComponent(id)+'/evidence')
          if(current){setRegistered(approved.evidence_run_id);onRegistered()}
        }
      }catch(error){
        if(current){setProblem(error instanceof Error?error.message:'Job polling failed.');timer=window.setTimeout(poll,2500)}
      }
    }
    void poll()
    return ()=>{current=false;window.clearTimeout(timer)}
  },[job?.id,onRegistered])

  function choose(p:ExecutionProfile){
    setProfile(p.id)
    setDraft(Object.fromEntries(Object.entries(p.fields).map(([key,field])=>[key,String(field.default)])))
    setChecked(undefined);setConfirmed(false);setProblem('')
  }
  function payload(){
    if(!selected)throw Error('Choose an available profile.')
    const configuration=Object.fromEntries(Object.entries(draft).map(([key,value])=>{
      const field=selected.fields[key],index=Number(value)
      if(!field||!/^\d+$/.test(value)||!Number.isSafeInteger(index)||index<field.min||index>field.max)throw Error(`Enter ${key} from ${field?.min} to ${field?.max}.`)
      return [key,index]
    }))
    return {profile_id:profileId,configuration}
  }
  async function check(){
    setProblem('');setChecked(undefined);setBusy(true)
    try{setChecked(await execution<Preflight>('/preflight',payload()))}
    catch(error){setProblem(error instanceof Error?error.message:'Preflight failed.')}
    finally{setBusy(false)}
  }
  async function launch(){
    setProblem('');setBusy(true)
    try{
      const next=await execution<JobStatus>('/jobs',{...payload(),token:checked?.token,confirm_actual:confirmed})
      setJob(next);setRegistered('');setEvents([]);setCancelFeedback('')
      sessionStorage.setItem('fedalign.job.'+mode,next.id)
    }catch(error){setProblem(error instanceof Error?error.message:'Launch failed.')}
    finally{setChecked(undefined);setBusy(false)}
  }
  async function cancel(){
    if(!job)return
    const target='/jobs/'+encodeURIComponent(job.id)
    setCancelling(true);setCancelFeedback('Sending cancellation request…')
    try{
      const next=await execution<JobStatus>(target+'/cancel',{})
      setJob(previous=>mergeJob(previous,next))
      setCancelFeedback('')
    }catch(error){
      try{
        const latest=await execution<JobStatus>(target)
        setJob(latest)
        setCancelFeedback(latest.state==='completed'?'The job completed before cancellation could be applied. Its evidence is still available.':
          (error instanceof Error?error.message:'Cancellation could not be confirmed.'))
      }catch{setCancelFeedback('Cancellation could not be confirmed. The monitor will continue checking the job.')}
    }finally{setCancelling(false)}
  }
  const latest=events.at(-1)
  return <>
    {job&&<section className="job-action panel" aria-label="Current job controls">
      <div><strong>Current job</strong> <Badge tone={job.state}>{job.state.replaceAll('_',' ')}</Badge>
        <p role="status">{cancelFeedback||(job.state==='cancelled'?'Cancellation confirmed. The worker has exited.':
          job.state==='cancellation_requested'?'Cancellation requested. Waiting for confirmation that the worker has exited.':
          job.state==='completed'?'Job completed. Cancellation is no longer available.':
          active(job)?'Cancel this job while the worker is active.':'Inspect the outcome in the execution monitor.')}</p></div>
      {active(job)&&<button className="button cancel-control" disabled={cancelling||job.state==='cancellation_requested'} onClick={cancel}><Square size={15}/> Cancel job</button>}
    </section>}
    <section className="panel"><SectionHead title={actual?'Actual-model profiles':'Lightweight profiles'} subtitle={actual?'Existing pinned CPU runner. Readiness depends on local assets and host limits.':'Existing Flower simulation. Synthetic deltas exercise the federation and transport.'}><Badge>{actual?'Guarded CPU':'Synthetic execution'}</Badge></SectionHead>
      {!selected?<Empty>Execution profiles unavailable.</Empty>:<>
        <label className="picker">Execution profile<select aria-label="Execution profile" value={profileId} disabled={busy||active(job)} onChange={e=>{const p=profiles.find(item=>item.id===e.target.value);if(p)choose(p)}}>{profiles.map(p=><option key={p.id} value={p.id}>{p.label}</option>)}</select></label>
        <div className="mechanism-fields">{Object.entries(selected.fields).map(([id,field])=><label key={id}>{id}<input type="number" min={field.min} max={field.max}
          disabled={busy||active(job)} value={draft[id]??''} onChange={e=>{setDraft({...draft,[id]:e.target.value});setChecked(undefined)}}/></label>)}</div>
        <details><summary>Runner configuration and limits</summary><dl className="definitions">{labels.filter(key=>key in selected.config).map(key=>
          <div key={key}><dt>{key.replaceAll('_',' ')}</dt><dd>{draft[key]??describe(selected.config[key])}</dd></div>)}
          {Object.entries((selected.config.resources??{}) as Record<string,unknown>).map(([key,value])=><div key={key}><dt>{key.replaceAll('_',' ')}</dt><dd>{describe(value)}</dd></div>)}</dl></details>
        {checklist&&<>
          <div className="interaction-toolbar"><Badge tone={checklist.ready?'completed':'failed'}>{checklist.ready?'Ready':'Blocked'}</Badge><span>{checklist.configuration_valid?'Configuration validated':'Configuration rejected'}</span></div>
          {!!checklist.blocking_reasons.length&&<ul>{checklist.blocking_reasons.map(reason=><li key={reason}>{reason}</li>)}</ul>}
          {!!checklist.assets.length&&<ul>{checklist.assets.map(asset=><li key={asset.name}>{asset.name} · {asset.available?'Available':'Missing'}</li>)}</ul>}
          {checklist.resources&&<div className="inline-stats"><Stat label="Available host RAM" value={bytes(checklist.resources.memory_available_bytes)}/>
            <Stat label="Available disk" value={bytes(checklist.resources.disk_free_bytes)}/><Stat label="Host RAM load" value={number(checklist.resources.memory_load_percent,1)+'%'}/></div>}
        </>}
        {actual&&<label><input type="checkbox" checked={confirmed} onChange={event=>setConfirmed(event.target.checked)}/> Confirm loading the cached model and running this profile</label>}
        <div className="interaction-toolbar">
          <button className="button" disabled={busy||active(job)} onClick={check}><ShieldCheck size={15}/> Run preflight</button>
          <button className="button primary" disabled={busy||active(job)||!checked?.token||(actual&&!confirmed)} onClick={launch}><Play size={15}/> Launch experiment</button>
        </div>
      </>}
      {problem&&<p className="validation" role="alert">{problem}</p>}
    </section>
    <section className="panel"><SectionHead title="Execution monitor"/>
      {!!history.length&&<label className="picker">Job history<select aria-label="Job history" value={job?.id??''} disabled={cancelling} onChange={event=>{
        const found=history.find(item=>item.id===event.target.value)
        if(found){setJob(found);setEvents([]);setRegistered('');sessionStorage.setItem('fedalign.job.'+mode,found.id)}
      }}><option value="">Choose a job</option>{history.map(item=><option key={item.id} value={item.id}>{item.profile_id} · {item.state} · {item.id}</option>)}</select></label>}
      {!job?<Empty>No job opened in this session.</Empty>:<>
        <div className="interaction-toolbar"><Badge tone={job.state}>{job.state.replaceAll('_',' ')}</Badge><span className="mono">{job.id}</span>
          <span>{job.source.replaceAll('_',' ')}</span>
        </div>
        <div className="inline-stats"><Stat label="Recorded events" value={number(events.length)}/>
          <Stat label="Completed rounds" value={number(events.filter(e=>e.event_type==='round_completed').length)}/>
          <Stat label="Completed clients · latest event" value={number(latest?.clients_completed)}/>
          <Stat label="Validated optimizer steps" value={number(latest?.recorded_optimizer_steps)}/></div>
        <p className="muted">{job.started_at?'Started '+new Date(job.started_at).toLocaleString():'Start time unavailable'}{job.ended_at?' · Ended '+new Date(job.ended_at).toLocaleString():''}</p>
        {job.failure_code&&<p role="status">Failure · {job.failure_code}</p>}
        {!!events.length&&<details><summary>Inspect recorded execution events</summary><div className="table-scroll"><table><thead><tr><th>Event</th><th>Round</th><th>Clients</th><th>Optimizer steps</th><th>Training loss</th><th>Held-out loss</th><th>Serialized uplink</th></tr></thead>
          <tbody>{events.map((e,i)=><tr key={i}><td>{e.event_type.replaceAll('_',' ')}</td><td>{e.round}</td><td>{e.clients_completed}</td><td>{e.recorded_optimizer_steps}</td>
            <td>{number(e.metrics.training_loss)}</td><td>{number(e.metrics.validation_loss)}</td><td>{bytes(e.metrics.transmitted_uplink_bytes)}</td></tr>)}</tbody></table></div></details>}
        {registered&&<a className="text-link" href={runLink(registered)}>Open registered evidence <ArrowUpRight size={15}/></a>}
      </>}
    </section>
  </>
}
