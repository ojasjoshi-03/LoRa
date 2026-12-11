export type Segment={text:string;changed:boolean}

export function responseDiff(left:string,right:string):[Segment[],Segment[]]{
  if(left===right)return [[{text:left,changed:false}],[{text:right,changed:false}]]
  const tokens=(value:string)=>value.match(/\s+|[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]/gu)??[]
  const a=tokens(left),b=tokens(right)
  if(a.length*b.length>500000)return [[{text:left,changed:true}],[{text:right,changed:true}]]
  const width=b.length+1
  const lengths=new Uint16Array((a.length+1)*width)
  for(let i=a.length-1;i>=0;i--)for(let j=b.length-1;j>=0;j--){
    const at=i*width+j
    lengths[at]=a[i]===b[j]?1+lengths[at+width+1]:Math.max(lengths[at+width],lengths[at+1])
  }
  const before:Segment[]=[],after:Segment[]=[]
  const add=(into:Segment[],text:string,changed:boolean)=>{
    const previous=into.at(-1)
    if(previous?.changed===changed)previous.text+=text
    else into.push({text,changed})
  }
  let i=0,j=0
  while(i<a.length||j<b.length){
    if(i<a.length&&j<b.length&&a[i]===b[j]){
      add(before,a[i++],false);add(after,b[j++],false)
    }else if(j===b.length||i<a.length&&lengths[(i+1)*width+j]>=lengths[i*width+j+1]){
      add(before,a[i++],true)
    }else add(after,b[j++],true)
  }
  return [before,after]
}

export function summarizeResponses(prompts:{id:string}[],responses:{prompt_id:string;checkpoint_id:string;response:string}[]){
  const text=new Map(responses.map(row=>[row.prompt_id+'|'+row.checkpoint_id,row.response]))
  function count(left:string,right:string){
    const rows=prompts.map(prompt=>[text.get(prompt.id+'|'+left),text.get(prompt.id+'|'+right)])
    if(rows.some(row=>row.some(value=>value===undefined)))return null
    const equal=rows.filter(([a,b])=>a===b).length
    return {equal,changed:rows.length-equal,total:rows.length}
  }
  return {
    sft:count('m2-sft','m7-sft'),
    dpoFP32:count('m2-sft','m7-dpo-fp32'),
    dpoAdaptive:count('m2-sft','m7-dpo-adaptive'),
    agreement:count('m7-dpo-fp32','m7-dpo-adaptive'),
  }
}
