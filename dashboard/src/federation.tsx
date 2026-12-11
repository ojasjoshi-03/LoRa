import { ArrowLeft, ArrowRight, Minus, Plus, RotateCcw } from 'lucide-react'
import { useRef, useState } from 'react'
import type { Run } from './contracts'
import { Badge, bytes, Empty, number, runLink, SectionHead, Stat, Topology } from './components'
import { processedExamples, weightedDelta } from './federation-evidence'

const lifecycle = [
  ['Initialize global adapter','Pinned model and starting adapter','Establish the starting parameters and roster','A shared starting adapter','Give participants a common starting point.','global',0],
  ['Distribute adapter','Starting global adapter','Send the same adapter to participating clients','One starting adapter per logical client','Keep local updates relative to the same global state.','clients',0],
  ['Local adaptation','Global adapter and local inputs','Run LoRA training on the scheduled local examples','Locally updated adapter','Perform each client’s bounded adaptation locally.','clients',0],
  ['Generate delta','Starting and local adapters','Subtract the starting adapter from the local adapter','Client parameter difference Δᵢ','Represent only the change required by aggregation.','clients',1],
  ['Prepare transport','Client delta','Encode the update using the selected transport','Serialized payload sent to the coordinator','Measure transport bytes and apply adaptive encoding where selected.','transport',1],
  ['Weighted aggregation','Decoded client deltas and weights','Take a weighted mean and add it to the starting global adapter','Updated global adapter','Combine deltas using normalized contributions.','aggregation',2],
  ['Central evaluation','Updated adapter and held-out data','Evaluate the global adapter','Recorded held-out measurements','Assess the combined update using the available evaluation evidence.','evaluation',3],
] as const

export function CollaborationScenario({run}:{run:Run}){
  const [position,setPosition]=useState(0)
  const event=run.events.filter(item=>item.event_type==='round_completed').at(-1)
  const actual=run.source==='recorded_actual_model'
  const examples=[
    {name:'Campus Library',preference:'Favor concise answers backed by a source.'},
    {name:'Community Learning Center',preference:'Favor clear step-by-step explanations for beginners.'},
  ]
  const steps=[
    ['Starting checkpoint',run.config.model,'Choose the shared base and agreed starting adapter.',actual?'Pinned base and initial adapter':'Synthetic starting tensors','Give every client a common reference.','#alignment','Alignment Laboratory'],
    ['Distribute adapter','Starting adapter','Send the same global adapter to each eligible logical client.',run.config.expected_roster.join(', '),'Keep client adaptation anchored to the same parameters.','#experiments/'+encodeURIComponent(run.id),'Replay selected run'],
    ['Local data',actual?run.config.dataset:'Synthetic update fixture','Assign each client a local shard or fixture input.','Local examples stay on the illustrative client side.','The update interface carries deltas. The measured clients shared a process and source dataset.','#privacy','Privacy Laboratory'],
    ['Client adaptation','Local inputs and starting adapter',actual?'Run the recorded local '+run.config.training_method.toUpperCase()+' adaptation.':'Generate numerical fixture inputs.','Local adapter update or synthetic tensor.','Separate preference learning from the transport-only demonstration.','#alignment','Alignment Laboratory'],
    ['Generate delta','Starting and client-side adapter','Subtract the shared starting adapter from each local adapter.','DeltaLoRA tensors.','Send the parameter change used by weighted aggregation.','#alignment','Alignment Laboratory'],
    ['Encode payload','DeltaLoRA tensors',run.config.transport==='adaptive_bundle'?'Choose norm-based tiers, prune the low tier and quantize.':'Serialize the recorded transport representation.',run.config.transport,'Reduce the serialized payload when adaptive encoding is selected.','#compression','Compression Laboratory'],
    ['Transport',run.config.transport,'Send serialized client contributions to the logical coordinator.',bytes(event?.metrics.transmitted_uplink_bytes)+' recorded uplink.','Account for bytes at the transport boundary. Privacy settings are shown below.','#privacy','Privacy Laboratory'],
    ['Weighted aggregation','Received contributions','Reconstruct updates as needed and combine using assigned weights.','Weighted global delta.','Keep aggregation consistent with the configured client allocation.','#evidence/'+encodeURIComponent(run.id),'Evidence Vault'],
    ['Updated global adapter','Starting global adapter and weighted delta',actual?'Apply the aggregate and evaluate held-out data.':'Complete the numerical aggregation check.','Held-out loss '+number(event?.metrics.validation_loss)+'.','Check the resulting global state using the available recorded evidence.','#evidence/'+encodeURIComponent(run.id),'Approved artifacts'],
    ['Compare responses','Approved trained checkpoints and predefined prompts','Read matched recorded continuations in the Playground.','Side-by-side output and text differences.','Inspect observed behavior and its limitations.','#alignment/playground','Compare model responses'],
  ]
  const [title,input,operation,output,reason,href,link]=steps[position]
  return <section className="panel"><SectionHead title="Two institutions, one shared adapter" subtitle="Illustrative organizations and preferences. Metrics come from the selected run.">
    <Badge>Conceptual scenario</Badge></SectionHead>
    <div className="comparison-grid">{run.config.expected_roster.map((client,i)=><article className="response-panel" key={client}>
      <strong>{examples[i]?.name??'Additional illustrative participant'}</strong><p>{examples[i]?.preference??'Apply its own local preference policy.'}</p>
      <p className="mono">Logical slot {client}</p><div className="inline-stats">
        <Stat label="Assigned examples" value={number(run.config.assigned_examples[client])}/>
        <Stat label="Processed examples" value={processedExamples(run.config.training_method,run.status,event?.round??null,event?.processed_examples_by_client,client).label}/>
        <Stat label="Aggregation weight" value={number(run.config.aggregation_weights[client])}/>
      </div></article>)}</div>
    <p className="muted">{actual?`Recorded ${run.config.training_method.toUpperCase()} · local step budget ${number(run.config.optimizer_steps_per_client_round)} · ${run.config.transport} transport.`:'Selected run is synthetic. This demonstrates update transport and aggregation.'}</p>
    <p className="muted">DP {run.config.dp_enabled?'enabled':'disabled'} · masking {run.config.masking_enabled?'enabled':'disabled'} · held-out loss {number(event?.metrics.validation_loss)}.</p>
    <div className="scenario-walkthrough">
      <SectionHead title={title} subtitle={`Stage ${position+1} of ${steps.length} · conceptual walkthrough`}/>
      <div className="step-strip" aria-label="Institution stages">{steps.map(([label],index)=><button key={label} className="button" aria-pressed={position===index} onClick={()=>setPosition(index)}>{label}</button>)}</div>
      <dl className="definitions"><div><dt>Input</dt><dd>{input}</dd></div><div><dt>Operation</dt><dd>{operation}</dd></div>
        <div><dt>Output</dt><dd>{output}</dd></div><div><dt>Purpose</dt><dd>{reason}</dd></div></dl>
      <div className="interaction-toolbar"><button className="icon-button" aria-label="Previous institution stage" disabled={!position} onClick={()=>setPosition(position-1)}><ArrowLeft size={15}/></button>
        <button className="icon-button" aria-label="Next institution stage" disabled={position===steps.length-1} onClick={()=>setPosition(position+1)}><ArrowRight size={15}/></button>
        <a className="text-link" href={href}>{link} <ArrowRight size={14}/></a></div>
    </div>
    <div className="interaction-toolbar"><a className="text-link" href="#compression">Compression Laboratory <ArrowRight size={14}/></a>
      <a className="text-link" href="#privacy">Privacy Laboratory <ArrowRight size={14}/></a>
      <a className="text-link" href="#alignment/playground">Alignment Playground <ArrowRight size={14}/></a>
      <a className="text-link" href={'#experiments/'+encodeURIComponent(run.id)}>Replay selected run <ArrowRight size={14}/></a></div>
  </section>
}

export function FederationGraph({run,compact=false}:{run:Run;compact?:boolean}){
  const [node,setNode]=useState('global')
  const [step,setStep]=useState(0)
  const [zoom,setZoom]=useState(1)
  const [pan,setPan]=useState({x:0,y:0})
  const rounds=run.events.filter(e=>e.event_type==='round_completed')
  const [roundNumber,setRound]=useState(rounds.at(-1)?.round)
  const observed=rounds.find(event=>event.round===roundNumber)
  const drag=useRef<{x:number;y:number;panX:number;panY:number}|null>(null)
  const cfg=run.config
  const weightSum=Object.values(cfg.aggregation_weights).reduce((total,weight)=>total+weight,0)
  const client=cfg.expected_roster.includes(node) ? node : node==='clients' ? cfg.expected_roster[0] : undefined
  const [stage,input,operation,output,purpose,,connection]=lifecycle[step]
  const describeProcessed=(id:string)=>processedExamples(cfg.training_method,run.status,observed?.round??null,observed?.processed_examples_by_client,id)
  const illustration=weightedDelta(10,cfg.expected_roster.map((_,i)=>i+1),cfg.expected_roster.map(id=>cfg.aggregation_weights[id]))
  const changeStep=(next:number)=>{setStep(next);setNode(lifecycle[next][5])}
  const changeZoom=(amount:number)=>setZoom(value=>Math.min(2,Math.max(.6,value+amount)))
  return <div className="federation-graph">
    {!compact&&<p className="graph-help">Select a node to inspect it. Drag the canvas or focus it and use arrow keys to pan.</p>}
    {!compact&&<div className="interaction-toolbar graph-controls" aria-label="Topology view controls">
      <button className="button" aria-label="Zoom out" onClick={()=>changeZoom(-.2)}><Minus size={16}/> Zoom out</button>
      <span className="mono">{number(zoom*100,0)}%</span>
      <button className="button" aria-label="Zoom in" onClick={()=>changeZoom(.2)}><Plus size={16}/> Zoom in</button>
      <button className="button" onClick={()=>{setZoom(1);setPan({x:0,y:0})}}><RotateCcw size={14}/> Reset view</button>
      {!!rounds.length&&<label className="picker round-picker">Recorded round<select aria-label="Recorded round" value={roundNumber??''} onChange={e=>setRound(Number(e.target.value))}>{rounds.map(e=><option key={e.round} value={e.round}>Round {e.round}</option>)}</select></label>}
    </div>}
    <div className={'graph-window '+(compact?'compact':'')} tabIndex={compact?undefined:0} aria-label="Federation graph. Use arrow keys to pan."
      onPointerDown={event=>{if(compact||(event.target as HTMLElement).closest('button,a'))return;drag.current={x:event.clientX,y:event.clientY,panX:pan.x,panY:pan.y};event.currentTarget.setPointerCapture(event.pointerId)}}
      onPointerMove={event=>{const start=drag.current;if(start)setPan({x:start.panX+event.clientX-start.x,y:start.panY+event.clientY-start.y})}}
      onPointerUp={()=>{drag.current=null}} onPointerCancel={()=>{drag.current=null}}
      onKeyDown={event=>{if(event.target!==event.currentTarget||compact)return;const keys:Record<string,[number,number]>={ArrowLeft:[-22,0],ArrowRight:[22,0],ArrowUp:[0,-22],ArrowDown:[0,22]};const offset=keys[event.key];if(offset){event.preventDefault();setPan(p=>({x:p.x+offset[0],y:p.y+offset[1]}))}}}>
      <div data-testid="topology-transform" style={{transform:compact?undefined:`translate(${pan.x}px,${pan.y}px) scale(${zoom})`}}><Topology run={run} active={client??node} onSelect={setNode} connection={compact?undefined:connection}/></div>
    </div>
    <div className="graph-inspector" aria-live="polite">
      {client?<><strong>{client}</strong> <Badge>{observed?.processed_examples_by_client?.[client]!=null?'Recorded participation':'Participation unavailable'}</Badge>
        <div className="inline-stats"><Stat label="Assigned examples" value={number(cfg.assigned_examples[client])}/><Stat label="Processed examples" value={describeProcessed(client).label} help={describeProcessed(client).reason}/>
          <Stat label="Aggregation weight" value={number(cfg.aggregation_weights[client])}/><Stat label="Normalized weight" value={weightSum?number(cfg.aggregation_weights[client]/weightSum*100,2)+'%':'Unavailable'}/>
          <Stat label="Validated client steps" value={number(observed?.clients_completed===cfg.num_clients && observed.round_optimizer_steps===cfg.num_clients*cfg.optimizer_steps_per_client_round ? cfg.optimizer_steps_per_client_round:null)} help="Derived for a verified full-roster round"/></div></>:
      node==='transport'?<><strong>Transport</strong><p>{cfg.transport} · {bytes(observed?.metrics.transmitted_uplink_bytes)} serialized</p><a className="text-link" href="#compression">Compression Laboratory <ArrowRight size={14}/></a></>:
      node==='aggregation'?<><strong>FedAvg weight shares</strong><p className="mono">Δglobal = Σ (wᵢ / Σ w) Δᵢ</p><p className="mono">Updated adapter = Starting adapter + Δglobal</p>
        {!!weightSum&&<div className="weight-segments">{cfg.expected_roster.map(id=><span key={id} style={{flex:cfg.aggregation_weights[id]}} title={id+' · '+number(cfg.aggregation_weights[id]/weightSum*100,2)+'%'}/>)}</div>}
        <p>{cfg.expected_roster.map(id=>id+' '+number(cfg.aggregation_weights[id]/weightSum*100,2)+'%').join(' · ')}</p>
        {illustration&&<details><summary>Conceptual numeric example</summary><p>Start at 10 and use illustrative scalar updates {cfg.expected_roster.map((_,i)=>i+1).join(', ')} with the displayed weights. The weighted delta is {number(illustration.delta)} and the updated value is {number(illustration.updated)}.</p></details>}</>:
      node==='evaluation'?<><strong>Central evaluation</strong><p>Held-out loss {number(observed?.metrics.validation_loss)} · {number(observed?.held_out.evaluated_pairs??observed?.held_out.evaluated_examples)} evaluated items</p><a className="text-link" href={'#alignment/'+encodeURIComponent(run.id)}>Alignment Laboratory <ArrowRight size={14}/></a></>:
      <><strong>Global LoRA adapter</strong><p>{cfg.model} · {number(run.adapter?.parameters??observed?.trainable_parameters)} trainable parameters</p><a className="text-link" href={runLink(run.id)}>Inspect run evidence <ArrowRight size={14}/></a></>}
    </div>
    {!compact&&<section className="lifecycle"><SectionHead title="Guided federation lifecycle" subtitle="Conceptual stage order. The recorded timeline is available in Experiment Studio."/>
      <div className="step-strip">{lifecycle.map(([label],i)=><button key={label} className="button" aria-pressed={i===step} onClick={()=>changeStep(i)}>{label}</button>)}</div>
      <dl className="stage-fields" aria-label={stage}><div><dt>Input</dt><dd>{input}</dd></div><div><dt>Operation</dt><dd>{cfg.training_method==='simulation'&&step===2?'Generate synthetic client updates with no model training.':operation}</dd></div>
        <div><dt>Output</dt><dd>{cfg.training_method==='simulation'&&step===2?'Synthetic numerical deltas.':cfg.training_method==='simulation'&&step===6?'No model evaluation for this transport-only run.':output}</dd></div><div><dt>Purpose</dt><dd>{purpose}</dd></div></dl>
      <div className="interaction-toolbar"><button className="icon-button" aria-label="Previous stage" disabled={step===0} onClick={()=>changeStep(step-1)}><ArrowLeft size={15}/></button>
        <button className="icon-button" aria-label="Next stage" disabled={step===lifecycle.length-1} onClick={()=>changeStep(step+1)}><ArrowRight size={15}/></button>
        <a className="text-link" href={'#experiments/'+encodeURIComponent(run.id)}>Recorded event timeline</a></div>
    </section>}
    {!compact&&<section className="allocation"><SectionHead title="Client allocation" subtitle={observed?'Recorded round '+observed.round:'No completed training round'}/>
      <div className="table-scroll"><table><thead><tr><th>Logical client</th><th>Assigned examples</th><th>Processed examples</th><th>Aggregation weight</th><th>Normalized weight</th></tr></thead>
        <tbody>{cfg.expected_roster.map(id=>{const processed=describeProcessed(id);return <tr key={id}><td className="mono">{id}</td>
          <td>{number(cfg.assigned_examples[id])}</td><td>{processed.label}{processed.label==='Unavailable'||processed.label==='Not applicable'?<small>{processed.reason}</small>:null}</td>
          <td>{number(cfg.aggregation_weights[id])}</td><td>{weightSum?number(cfg.aggregation_weights[id]/weightSum*100,2)+'%':'Unavailable'}</td></tr>})}</tbody></table></div>
      <details><summary>How to read the client counts</summary><p>Assigned examples are allocated to a local dataset. Processed examples are consumed in the selected round. Aggregation weights determine each client’s influence on the global delta.</p></details>
    </section>}
    {!compact&&!rounds.length&&<Empty>No completed round was recorded for this attempt.</Empty>}
  </div>
}
