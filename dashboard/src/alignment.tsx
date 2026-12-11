import { ArrowRight } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { Comparison, Overview, Run } from './contracts'
import { Badge, Empty, finalFor, Intro, number, runLink, RunPicker, SectionHead, Stat, titleFor } from './components'
import { Playground } from './playground'

const loraParts = [
  ['W','Frozen pretrained weights','The pretrained projection remains fixed. Training stores an adapter update alongside it.'],
  ['A','Low-rank input matrix','The input is projected down to the adapter rank.'],
  ['B','Low-rank output matrix','The result is projected back to the size of the target projection.'],
  ['α/r','Scaling','The update is multiplied by alpha divided by rank before addition to the projection.'],
]

function LoRA({run}:{run?:Run}){
  const [part,setPart]=useState(0)
  const [filter,setFilter]=useState('')
  const adapter=run?.adapter
  const base=run?.approved?.base_parameters
  const fraction=base&&adapter ? adapter.parameters/(base+adapter.parameters)*100:null
  const schema=adapter?.tensor_schema?.filter(row=>row.name.toLowerCase().includes(filter.toLowerCase()))??[]
  return <>
    <section className="panel"><SectionHead title="Low-rank adapter"><Badge>Mathematical illustration</Badge></SectionHead>
      <p className="formula">W′ = W + (α / r)BA</p>
      <div className="step-strip">{loraParts.map(([symbol,label],index)=><button className="button" aria-pressed={part===index} key={symbol} onClick={()=>setPart(index)}>{symbol} · {label}</button>)}</div>
      <p className="explanation"><strong>{loraParts[part][1]}</strong> {loraParts[part][2]}</p>
      {adapter&&run?<><div className="inline-stats">
        <Stat label="Rank" value={number(adapter.rank)}/><Stat label="Alpha" value={number(adapter.alpha)}/><Stat label="Scaling α/r" value={number(adapter.alpha/adapter.rank)}/>
        <Stat label="Trainable parameters" value={number(adapter.parameters)}/><Stat label="Trainable fraction" value={fraction==null?'Unavailable':number(fraction,5)+'%'}/>
      </div><p className="muted">Target attention projections <span className="mono">{adapter.targets.join(', ')}</span></p>
        {fraction!=null&&<><div className="fraction-track" role="img" aria-label={number(fraction,5)+' percent trainable'}><span style={{width:fraction+'%'}}/></div><small>Fraction uses the recorded FP32 base size and the schema’s adapter count.</small></>}
        <p><a className="text-link" href={runLink(run.id)}>Open adapter provenance <ArrowRight size={14}/></a></p>
      </>:<Empty>Approved adapter metadata unavailable for this attempt.</Empty>}</section>
    {adapter?.tensor_schema&&<details className="panel research-details"><summary>Tensor schema · {number(adapter.tensors)} tensors</summary>
      <p className="muted">Approved names, shapes and dtypes</p>
      <label className="picker">Filter tensors<input placeholder="Filter by name" value={filter} onChange={e=>setFilter(e.target.value)}/></label>
      <p className="muted">{number(schema.length)} matching tensors</p>
      {schema.length?<div className="table-scroll schema-table"><table><thead><tr><th>Name</th><th>Shape</th><th>Dtype</th></tr></thead>
        <tbody>{schema.map(row=><tr key={row.name}><td className="mono">{row.name}</td><td>{row.shape.join(' × ')}</td><td>{row.dtype}</td></tr>)}</tbody></table></div>:<Empty>No matching tensors.</Empty>}
    </details>}
  </>
}

function LossChart({runs}:{runs:Run[]}){
  const points=runs.flatMap((run,series)=>run.events.filter(e=>e.metrics.validation_loss!=null).map(event=>({run,series,event,value:event.metrics.validation_loss!})))
  const [selection,setSelection]=useState<string>()
  if(!points.length)return <Empty>No recorded loss points are available.</Empty>
  const values=points.map(p=>p.value)
  const low=Math.min(...values), high=Math.max(...values), span=high-low||1
  const furthest=Math.max(...points.map(p=>p.event.round),1)
  const active=points.find(p=>p.run.id+':'+p.event.round===selection)??points[0]
  return <><div className="loss-chart" role="group" aria-label="Recorded loss points by round">
    <div className="loss-axis"><span>{number(high)}</span><span>{number(low)}</span></div>
    <div className="loss-plot">{points.map(p=><button key={p.run.id+':'+p.event.round} aria-label={titleFor(p.run)+' round '+p.event.round+' loss '+number(p.value)}
      title={titleFor(p.run)+' · '+number(p.value)} className={'plot-dot series-'+p.series%3}
      style={{left:(7+(p.event.round/furthest)*86)+'%',bottom:(9+(p.value-low)/span*82)+'%'}}
      aria-pressed={p===active} onClick={()=>setSelection(p.run.id+':'+p.event.round)}/>)}</div>
    <span className="axis-start">Baseline</span><span className="axis-end">Round {furthest}</span>
  </div><p className="muted">{active.run.id} · round {active.event.round} · loss <strong>{number(active.value)}</strong> · <a className="text-link" href={runLink(active.run.id)}>Source evidence</a></p></>
}

function Evaluations({runs,method,comparison}:{runs:Run[];method:'sft'|'dpo';comparison:Comparison|null}){
  const sft=method==='sft'
  const completed=runs.filter(r=>r.config.training_method===method&&r.status==='completed')
  const pair=completed.filter(run=>comparison&&[comparison.fp32_run,comparison.adaptive_run].includes(run.id))
  const dpoIncreased=pair.length===2&&pair.every(run=>{
    const values=run.events.filter(event=>event.metrics.validation_loss!=null)
    return values.length>1&&values.at(-1)!.metrics.validation_loss!>values[0].metrics.validation_loss!
  })
  const outcomes=pair.map(finalFor)
  const accuracy=outcomes[0]?.metrics.preference_accuracy
  const pairCount=outcomes[0]?.held_out.evaluated_pairs
  const equalAccuracy=outcomes.length===2&&accuracy!=null&&pairCount!=null&&outcomes.every(
    event=>event?.metrics.preference_accuracy===accuracy&&event?.held_out.evaluated_pairs===pairCount)
  const negativeMargins=outcomes.length===2&&outcomes.every(event=>event?.held_out.reward_margin!=null&&event.held_out.reward_margin<0)
  return <>
    <section className="panel"><SectionHead title={sft?'Held-out causal loss':'Held-out DPO loss'} subtitle="Each point is a recorded evaluation."/>
      <LossChart runs={completed}/></section>
    <section className="panel"><SectionHead title="Evaluation ledger"/>
      <div className="table-scroll"><table><thead><tr><th>Experiment</th><th>Round</th><th>Held-out loss</th>
        {sft?<><th>Perplexity</th><th>Examples</th><th>Tokens</th><th>Train loss</th></>:<><th>Strict accuracy</th><th>Pairs</th><th>Ties</th><th>Chosen reward</th><th>Rejected reward</th><th>Margin</th></>}<th>Validated steps</th></tr></thead>
        <tbody>{completed.flatMap(run=>run.events.map(event=>{
          const held=event.held_out, metrics=event.metrics
          return <tr key={run.id+event.round}><td><a href={runLink(run.id)}>{titleFor(run)}</a></td><td>{event.round}</td><td>{number(metrics.validation_loss)}</td>
            {sft?<><td>{number(metrics.validation_loss==null?null:Math.exp(metrics.validation_loss))}</td><td>{number(held.evaluated_examples)}</td><td>{number(held.evaluated_tokens)}</td><td>{number(metrics.training_loss)}</td></>:
              <><td>{metrics.preference_accuracy==null?'Unavailable':number(metrics.preference_accuracy*100,2)+'%'}</td><td>{number(held.evaluated_pairs)}</td><td>{number(held.tie_count)}</td><td>{number(held.chosen_reward)}</td><td>{number(held.rejected_reward)}</td><td>{number(held.reward_margin)}</td></>}
            <td>{number(event.recorded_optimizer_steps)}</td></tr>
        }))}</tbody></table></div>
      {!completed.length&&<Empty>No completed run for this objective.</Empty>}
    </section>
    <section className="panel"><SectionHead title={sft?'Next-token supervision':'Preference objective'}><Badge>Conceptual illustration</Badge></SectionHead>
      <div className="concept-flow">{(sft?['Input tokens','Predict next token','Mask ignored targets','Sum token loss','Update LoRA']:
        ['Preference input','Chosen and rejected responses','Trainable policy + frozen reference','Preference objective','Update LoRA']).map(label=><span key={label}>{label}</span>)}</div>
      <p className="muted">{sft?'Perplexity is the exponential of mean held-out token loss. Evaluation excludes padding and ignored targets.':
        'Illustrative preference: a direct answer is chosen over a vague answer. Both responses are scored against the frozen reference.'}</p>
      {!sft&&<p className="muted">{equalAccuracy?`Both matched runs reached ${number(accuracy*pairCount,0)}/${pairCount} strict preferences. `:''}
        {dpoIncreased?'Held-out DPO loss increased in both matched runs. ':''}{negativeMargins?'Both final mean reward margins were negative. ':''}
        {pair.length===2?'The matched runs share the original SFT adapter and frozen reference recorded in the Evidence Vault. ':''}These measurements do not establish generalization or statistical equivalence.</p>}
    </section>
  </>
}

export function Alignment({runs,selected,select,data}:{runs:Run[];selected?:Run;select:(id:string)=>void;data:Overview}){
  const [view,setView]=useState<'LoRA'|'SFT'|'DPO'|'Playground'>(()=>location.hash==='#alignment/playground'?'Playground':'LoRA')
  useEffect(()=>{
    const navigate=()=>{if(location.hash==='#alignment/playground')setView('Playground')}
    window.addEventListener('hashchange',navigate)
    return ()=>window.removeEventListener('hashchange',navigate)
  },[])
  return <>{view==='Playground'?<h1 id="page-title" className="sr-only">Alignment Laboratory</h1>:
    <Intro title="Alignment Laboratory">Inspect adapter geometry and recorded outcomes for each objective.</Intro>}
    <div className="view-tabs" aria-label="Alignment view">{(['Playground','LoRA','SFT','DPO'] as const).map(name=><button key={name} className="button" aria-pressed={name===view} onClick={()=>setView(name)}>{name}</button>)}</div>
    {view==='Playground'?<Playground data={data}/>:view==='LoRA'?<><RunPicker runs={runs} selected={selected} select={select}/><LoRA key={selected?.id} run={selected}/></>:<Evaluations key={view} runs={runs} comparison={data.comparison} method={view==='SFT'?'sft':'dpo'}/>}</>
}
