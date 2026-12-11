import { ArrowDownToLine, ArrowRight, ArrowUpRight, Box, CircuitBoard, GitMerge, Layers3, Network, Server } from 'lucide-react'
import type { Comparison, Run, Source } from './contracts'

export const sourceLabels: Record<Source,string> = {
  recorded_actual_model:'Recorded actual model', actual_running_model:'Actual running model',
  controlled_privacy_fixture:'Controlled privacy fixture', synthetic_simulation:'Synthetic simulation',
  mathematical_illustration:'Mathematical illustration', unavailable:'Unavailable',
}
export const number = (n?:number|null, digits=6) => n == null ? 'Unavailable' : new Intl.NumberFormat('en-US',{maximumFractionDigits:digits}).format(n)
export const bytes = (n?:number|null) => n == null ? 'Unavailable' : n >= 1e6 ? number(n/1e6,2)+' MB' : number(n)+' B'
export const titleFor = (run:Run) => run.config.training_method.toUpperCase() + ' · ' + (run.config.transport === 'fp32' ? 'FP32' : run.config.transport === 'adaptive_bundle' ? 'Adaptive' : run.config.transport)
export const baselineFor = (run:Run) => run.events.find(event=>event.event_type==='baseline_evaluation')
export const finalFor = (run:Run) => run.events.filter(event=>event.event_type==='round_completed').at(-1)
export const runLink = (id:string) => '#evidence/'+encodeURIComponent(id)

export function Badge({children, tone='neutral'}:{children:React.ReactNode; tone?:string}){
  return <span className={'badge '+tone}>{children}</span>
}
export function Empty({children}:{children:React.ReactNode}){return <div className="empty">{children}</div>}
export function Intro({title, children}:{title:string; children:React.ReactNode}){
  return <header className="intro"><h1 id="page-title">{title}</h1><p>{children}</p></header>
}
export function SectionHead({title, subtitle, children}:{title:string; subtitle?:string; children?:React.ReactNode}){
  return <div className="section-head"><div><h2>{title}</h2>{subtitle&&<p>{subtitle}</p>}</div>{children}</div>
}
export function Stat({label,value,help}:{label:string;value:React.ReactNode;help?:string}){
  return <div className="stat"><span>{label}</span><strong>{value}</strong>{help&&<small>{help}</small>}</div>
}

export function Compression({comparison}: {comparison: Comparison|null}){
  if (!comparison) return <section className="panel"><SectionHead title="Serialized uplink"/><Empty>Comparable DPO transport measurements are unavailable.</Empty></section>
  const series = [
    { label:'FP32 baseline', value:comparison.fp32_bytes, id:comparison.fp32_run, className:'baseline' },
    { label:'Adaptive transport', value:comparison.adaptive_bytes, id:comparison.adaptive_run, className:'adaptive' },
  ]
  const max = Math.max(...series.map(entry=>entry.value))
  return <section className="panel flagship" aria-label="Measured DPO transport comparison">
    <div className="hero-heading"><span className="feature-icon"><Layers3 size={17}/></span><h2>Serialized uplink</h2><Badge>Matched DPO runs</Badge></div>
    <div className="flagship-body">
      <div className="hero-value"><strong data-testid="reduction">{number(comparison.reduction,2)}<span>%</span></strong>
        <div className="hero-caption">fewer serialized uplink bytes</div>
        <div className="ratio"><span data-testid="ratio">{number(comparison.ratio,2)}×</span> compression ratio</div>
      </div>
      <div className="bars" role="group" aria-label="Serialized uplink in bytes">
        {series.map(row=><div key={row.id} className="bar-row">
          <div className="bar-label"><a href={runLink(row.id)}>{row.label}</a><strong title={number(row.value)+' bytes'}>{bytes(row.value)}</strong></div>
          <div className="bar-track"><span data-testid={'bar-'+row.className} aria-label={number(row.value)+' bytes'} className={row.className} style={{width:(row.value/max)*100+'%'}}/></div>
        </div>)}
        <div className="axis"><span>0 MB</span><span>{bytes(max/2)}</span><span>{bytes(max)}</span></div>
      </div>
    </div>
    <div className="hero-foot"><span>Measured payload size at the Flower transport boundary.</span><a className="text-link" href={runLink(comparison.adaptive_run)}>Open source evidence <ArrowUpRight size={15}/></a></div>
  </section>
}

export function Topology({run,active,onSelect,connection}: {run:Run; active?:string; onSelect:(node:string)=>void;connection?:number}){
  const arrow=(index:number)=><ArrowRight className={'flow-arrow '+(connection===index?'flow-selected':'')} size={18} aria-hidden/>
  return <div className="topology" aria-label="Federated architecture derived from run">
    <button className="node start" aria-pressed={active==='global'} onClick={()=>onSelect('global')}><Server size={18}/><strong>Global LoRA</strong><span>Initial adapter</span></button>
    {arrow(0)}
    <div className="client-group"><span className="node-label">{run.config.training_method==='simulation'?'Synthetic client updates':'Local LoRA training'}</span>
      <div className="client-nodes">{run.config.expected_roster.map(id=><button className="client-node" aria-pressed={active===id} onClick={()=>onSelect(id)} key={id} data-testid="client-node"><CircuitBoard size={14}/><span>{id}</span><small title="Aggregation weight">w {number(run.config.aggregation_weights[id])}</small></button>)}</div>
    </div>
    {arrow(1)}
    <button className="node" aria-pressed={active==='transport'} onClick={()=>onSelect('transport')}><Network size={18}/><strong>Transport</strong><span>{titleFor(run).split(' · ')[1]}</span></button>
    {arrow(2)}
    <button className="node" aria-pressed={active==='aggregation'} onClick={()=>onSelect('aggregation')}><GitMerge size={18}/><strong>Weighted aggregation</strong><span>FedAvg</span></button>
    {arrow(3)}
    <button className="node end" aria-pressed={active==='evaluation'} onClick={()=>onSelect('evaluation')}><Box size={18}/><strong>Central evaluation</strong><span>Held-out data</span></button>
  </div>
}

export function RunPicker({runs, selected, select}: {runs:Run[]; selected?:Run; select:(id:string)=>void}){
  if (!runs.length) return null
  return <label className="picker"><span>Experiment</span><select aria-label="Experiment" value={selected?.id??''} onChange={e=>select(e.target.value)}>
    {runs.map(run=><option key={run.id} value={run.id}>{titleFor(run)} · {run.id}</option>)}
  </select></label>
}

export function RunTable({runs}: {runs:Run[]}){
  if (!runs.length) return <Empty>No matching evidence is available.</Empty>
  return <div className="table-scroll"><table><thead><tr><th>Run</th><th>Source</th><th>Status</th><th>Optimizer steps</th><th><span className="sr-only">Open</span></th></tr></thead>
    <tbody>{runs.map(run=><tr key={run.id}><td><strong>{titleFor(run)}</strong><small className="mono">{run.id}</small></td>
      <td>{sourceLabels[run.source]}</td><td><Badge tone={run.status}>{run.status}</Badge></td><td>{number(run.steps)}</td>
      <td><a className="icon-button" aria-label={'Open '+run.id} href={runLink(run.id)}><ArrowUpRight size={16}/></a></td></tr>)}</tbody></table></div>
}

export function Artifacts({run}:{run:Run}){
  return <div className="artifact-list">{run.artifacts.map(item=><div key={item.id}>
    <div><strong>{item.id.replaceAll('-',' ')}</strong><small className="mono">{item.path}</small></div>
    <a className="icon-button" aria-label={'Download '+item.id} href={'/api/experiments/'+encodeURIComponent(run.id)+'/artifacts/'+item.id}><ArrowDownToLine size={16}/></a>
  </div>)}</div>
}
