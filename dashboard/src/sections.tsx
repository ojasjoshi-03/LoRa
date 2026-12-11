import { ArrowRight, ArrowUpRight, ShieldCheck } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { Overview, Run } from './contracts'
import { Badge, baselineFor, Compression, Empty, finalFor, Intro, number, RunPicker, RunTable,
  SectionHead, sourceLabels, Stat, titleFor } from './components'

import { CollaborationScenario, FederationGraph } from './federation'
import { CompressionSandbox, PrivacyWorkbench } from './workbenches'
import { InferenceFinding, PlaygroundLink, SynopsisObjectives } from './playground'

type Selection = {runs:Run[]; selected?:Run; select:(id:string)=>void}
type Props = Selection & {data:Overview; presentation:boolean}
const enabled = (value?:boolean) => value === undefined ? 'Unavailable' : value ? 'Enabled' : 'Disabled'
const loss = (run:Run, phase:'baseline'|'final') => (phase==='baseline' ? baselineFor(run) : finalFor(run))?.metrics.validation_loss

export function CommandCenter({data,runs,selected,select,presentation}:Props){
  const accepted = runs.filter(run=>run.source==='recorded_actual_model'&&run.status==='completed')
  const verified = accepted.find(r=>r.id===selected?.id)??accepted[0]
  const matchedDpo = data.comparison ? [data.comparison.fp32_run,data.comparison.adaptive_run].map(id=>accepted.find(r=>r.id===id)) : []
  const lossesIncreased = matchedDpo.length>0 && matchedDpo.every(run=>{
    if (!run) return false
    const baseline=loss(run,'baseline'), final=loss(run,'final')
    return baseline!=null && final!=null && final>baseline
  })
  const flags=(field:'dp_enabled'|'masking_enabled')=> accepted.length ? enabled(accepted.some(r=>r.config[field])) : 'Unavailable'
  return <>
    <Intro title="Command Center">Centralized alignment brings client data together. FedAlign studies local LoRA updates, lower-cost communication and privacy mechanisms evaluated in controlled fixtures.</Intro>
    <div className="playground-entry"><PlaygroundLink/><a className="text-link" href="#federation/scenario">See the institution collaboration walkthrough <ArrowRight size={15}/></a></div>
    <InferenceFinding/>
    <div className="command-grid">
      <Compression comparison={data.comparison}/>
      <section className="panel run-overview"><SectionHead title="Run overview"/>
        <div className="overview-main"><Stat label="Completed profiles" value={number(data.completed)}/><Stat label="Validated optimizer steps" value={number(data.steps)}/></div>
        <div className="overview-adapter"><span>Trainable parameters</span><strong>{number(verified?.adapter?.parameters??finalForOrNothing(verified)?.trainable_parameters)}</strong>
          <small>{verified?.config.model.split('/').at(-1)??'Model unavailable'}</small></div>
        <a className="text-link" href="#experiments">Explore experiments <ArrowRight size={15}/></a>
      </section>
    </div>
    <section className="panel architecture"><SectionHead title="Federation at a glance" subtitle={verified?.execution_mode==='in_process_simulation'?'Logical clients in an in-process federated simulation.':verified?.execution_mode.replaceAll('_',' ')}>
      <RunPicker runs={accepted} selected={verified} select={select}/>
    </SectionHead>{verified?<FederationGraph key={verified.id} run={verified} compact/>:<Empty>Topology is unavailable until an accepted run is loaded.</Empty>}</section>
    {!presentation&&<details className="panel research-details"><summary>Experiment portfolio</summary><p><a className="text-link" href="#evidence">Evidence Vault <ArrowUpRight size={15}/></a></p>
      <div className="portfolio">{(['sft','dpo'] as const).map(method=><div key={method}><h3>{method.toUpperCase()}</h3><RunTable runs={accepted.filter(run=>run.config.training_method===method)}/></div>)}</div></details>}
    <section className="panel transparency"><SectionHead title="Research transparency"/>
      <div className="transparency-body"><span><ShieldCheck size={17}/> Actual-run DP: <b>{flags('dp_enabled')}</b></span><span>Actual-run masking: <b>{flags('masking_enabled')}</b></span><a className="text-link" href="#privacy">Privacy evidence <ArrowUpRight size={14}/></a></div>
      {lossesIncreased&&<p>Held-out DPO loss increased in both matched runs.</p>}
      {matchedDpo.length>0&&matchedDpo.every(run=>!!run&&(finalFor(run)?.held_out.reward_margin??Infinity)<0)&&<p>Both final DPO reward margins were negative.</p>}
      <p>Serialized uplink is measured at the transport boundary. These runs provide no estimate of network throughput or generalization.</p>
    </section>
    <SynopsisObjectives/>
    {!presentation&&<details className="panel research-details"><summary>Research capabilities</summary>
      <div className="capability-list">{data.capabilities.map(item=><div key={item.id}><strong>{item.label}</strong><Badge>{item.state}</Badge><p>{item.description}</p></div>)}</div>
    </details>}
  </>
}

function finalForOrNothing(run?:Run){return run ? finalFor(run) : undefined}

export function Federation({runs,selected,select}:Selection){
  const [scenario,setScenario]=useState(()=>location.hash==='#federation/scenario')
  useEffect(()=>{
    const open=()=>{if(location.hash==='#federation/scenario')setScenario(true)}
    window.addEventListener('hashchange',open)
    return ()=>window.removeEventListener('hashchange',open)
  },[])
  return <><Intro title="Federation Explorer">Inspect the logical federation and the aggregation inputs recorded for each experiment.</Intro>
    {selected&&<><div><button className="button" aria-pressed={scenario} onClick={()=>setScenario(!scenario)}>Institution collaboration scenario</button></div>
      {scenario&&<CollaborationScenario run={selected}/>}</>}
    <section className="panel architecture"><SectionHead title="Federation topology" subtitle={selected?sourceLabels[selected.source]+' · '+selected.execution_mode.replaceAll('_',' '):undefined}><RunPicker runs={runs} selected={selected} select={select}/></SectionHead>
      {selected?<FederationGraph key={selected.id} run={selected}/>:<Empty>No approved topology is available.</Empty>}</section></>
}

export function CompressionLab({data}:Props){
  const recorded=data.runs.filter(run=>run.source==='recorded_actual_model'&&run.status==='completed'&&
    !!data.comparison&&[data.comparison.fp32_run,data.comparison.adaptive_run].includes(run.id))
  return <><Intro title="Compression Laboratory">Compare the recorded payload savings, then trace how the adaptive codec treats synthetic inputs.</Intro>
    <section className="source-region recorded-region" aria-label="Recorded actual-model compression results">
    <SectionHead title="Recorded actual-model compression results" subtitle="Matched M7 DPO runs. Measurements cover serialized updates."><Badge>Recorded actual model</Badge></SectionHead>
    <Compression comparison={data.comparison}/>
    <details className="panel research-details"><summary>Recorded transport measurements</summary><div className="table-scroll"><table><thead><tr><th>Profile</th><th>FP32 equivalent</th><th>Transmitted</th><th>Sparsity</th><th>Aggregation reference error</th></tr></thead>
      <tbody>{recorded.map(run=>{const event=finalFor(run);return <tr key={run.id}>
        <td>{titleFor(run)}</td><td>{number(event?.metrics.original_uplink_bytes)}</td><td>{number(event?.metrics.transmitted_uplink_bytes)}</td>
        <td>{event?.metrics.overall_sparsity_percent==null?'Unavailable':number(event.metrics.overall_sparsity_percent)+'%'}</td>
        <td>{event?.aggregation_max_abs_reference_error?.toExponential(3)??'Unavailable'}</td></tr>})}</tbody></table></div>
      {!recorded.length&&<Empty>No matched recorded transport evidence is available.</Empty>}</details></section>
    <CompressionSandbox/></>
}

export function PrivacyLab({data}:Props){
  const actual=data.runs.filter(run=>run.source==='recorded_actual_model'&&run.status==='completed')
  const state=(field:'dp_enabled'|'masking_enabled')=>actual.length?enabled(actual.some(run=>run.config[field])):'Unavailable'
  return <><Intro title="Privacy Laboratory">Inspect the privacy settings used in actual runs and the separately verified mechanisms.</Intro>
    <section className="panel"><SectionHead title="Privacy in the recorded runs"/>
      <div className="interaction-toolbar"><Badge>Actual-run DP · {state('dp_enabled')}</Badge><Badge>Actual-run masking · {state('masking_enabled')}</Badge></div>
      <p>The interactive workbenches use controlled synthetic inputs. Numerical masking does not establish cryptographic secure aggregation. Conditional ideal accounting does not establish a finite-precision guarantee.</p>
      <details><summary>Inspect actual run privacy settings</summary>
      {data.runs.some(r=>r.source==='recorded_actual_model')?<div className="table-scroll"><table><thead><tr><th>Run</th><th>Differential privacy</th><th>Masking</th></tr></thead>
        <tbody>{data.runs.filter(r=>r.source==='recorded_actual_model').map(run=><tr key={run.id}><td>{run.id}</td><td>{enabled(run.config.dp_enabled)}</td><td>{enabled(run.config.masking_enabled)}</td></tr>)}</tbody></table></div>:<Empty>No actual-run privacy settings were found.</Empty>}</details></section>
    <PrivacyWorkbench/>
    <section className="panel"><SectionHead title="Controlled mechanism evidence">{data.fixture&&<Badge>{sourceLabels[data.fixture.source]}</Badge>}</SectionHead>
      {data.fixture?<details><summary>Inspect controlled fixture diagnostics</summary><dl className="definitions">{Object.entries(data.fixture.observations).map(([key,value])=><div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl><p className="source-path mono">{data.fixture.path}</p></details>:<Empty>Controlled fixture evidence is unavailable.</Empty>}
      <p className="muted">{data.capabilities.find(item=>item.id==='privacy')?.description}</p>
    </section></>
}
