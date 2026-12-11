export function processedExamples(method:string,status:string,round:number|null,values:Record<string,number|null>|null|undefined,client:string){
  if(method==='simulation')return {label:'Not applicable',reason:'Synthetic transport jobs do not process training examples.'}
  const value=values?.[client]
  if(value!=null)return {label:String(value),reason:'Recorded for the selected completed round.'}
  return {label:'Unavailable',reason:round==null
    ?status==='failed'?'The attempt failed before a training round completed.':'No completed training round is recorded.'
    :'The source event does not report this client’s processed count.'}
}

export function weightedDelta(start:number,updates:readonly number[],weights:readonly number[]){
  const total=weights.reduce((sum,weight)=>sum+weight,0)
  if(!total||updates.length!==weights.length)return null
  const delta=updates.reduce((sum,update,i)=>sum+update*weights[i]/total,0)
  return {delta,updated:start+delta}
}
