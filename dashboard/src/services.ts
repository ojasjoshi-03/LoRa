import type { Overview } from './contracts'

export async function loadOverview(signal: AbortSignal): Promise<Overview> {
  for (const delay of [0, 400, 1000]) {
    if (delay) await new Promise(resolve => setTimeout(resolve, delay))
    signal.throwIfAborted()
    const response = await fetch('/api/overview', {
      signal: AbortSignal.any([signal, AbortSignal.timeout(5000)]),
    }).catch(error => {
      if (signal.aborted) throw error
      return null
    })
    if (response?.ok) return response.json() as Promise<Overview>
    if (response && response.status < 500) {
      throw new Error(`Evidence API returned HTTP ${response.status}`)
    }
  }
  throw new Error('Evidence API did not respond successfully')
}

export type Observation = 'trusted_aggregate'|'individual_noisy_updates'
export type MechanismRequests = {
  compression:{tensors:number[][];sparsity:number}
  clipping:{vector:number[];bound:number}
  noise:{vector:number[];bound:number;multiplier:number;seed:number|null}
  masking:{clients:number[][];weights:number[];seed:number|null;enabled:boolean}
  accounting:{clipping_bound:number;noise_multiplier:number;weights:number[];releases:number;delta:number;observation:Observation}
}
type Source = {source:'synthetic_simulation'|'mathematical_illustration';implementation:string}
export type MechanismResults = {
  compression:Source&{threshold:number;fp32_bytes:number;adaptive_bytes:number;tensors:{
    name:string;tier:string;norm:number;scale:number;sparsity:number;max_error:number;
    original:number[];pruned:number[];quantized:number[];reconstructed:number[]
  }[]}
  clipping:Source&{original:number[];transformed:number[];original_norm:number;clipped_norm:number;scaling:number}
  noise:Source&{original:number[];transformed:number[];noise:number[];expected_std:number;sample_mean:number;sample_std:number}
  masking:Source&{contributions:number[][];before:number[];after:number[];cancellation_error:number}
  accounting:Source&{sensitivity:number;standard_deviation:number;composed_rho:number;conditional_epsilon:number}
}
export type MechanismName = keyof MechanismRequests
export type MechanismCapabilities = Record<MechanismName,boolean>

export async function compute<K extends MechanismName>(name:K, input:MechanismRequests[K]):Promise<MechanismResults[K]>{
  const response=await fetch('/api/mechanisms/'+name,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(input)})
  const json=await response.json()
  if(!response.ok) throw new Error(typeof json.detail==='string'?json.detail:'The service rejected the configuration.')
  return json
}

export type ExecutionProfile = {
  id:string; mode:'lightweight'|'actual_model'; label:string;
  config:Record<string,unknown>; fields:Record<string,{default:number;min:number;max:number}>; preflight:Preflight
}
export type ExecutionRequest = {profile_id:string; configuration:Record<string,number>}
export type Preflight = {
  ready:boolean; configuration_valid:boolean; assets_available:boolean;
  blocking_reasons:string[]; resources:{memory_available_bytes:number;memory_total_bytes:number;disk_free_bytes:number;memory_load_percent:number;device:string}|null
  assets:{name:string;available:boolean}[]; token:string|null
}
export type JobStatus = {
  id:string; profile_id:string; state:'starting'|'running'|'cancellation_requested'|'completed'|'failed'|'cancelled';
  source:'synthetic_simulation'|'actual_running_model'|'recorded_actual_model'|'unavailable';
  evidence_run_id:string|null; failure_code:string|null; started_at:string|null; ended_at:string|null
}
export type JobTelemetry = {job_id:string; events:import('./contracts').Event[]}

export async function execution<T>(path:string, body?:unknown):Promise<T>{
  const response=await fetch('/api/execution'+path,body===undefined?undefined:{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),
  })
  const data=await response.json()
  if(!response.ok) throw Error(typeof data.detail==='string'?data.detail:'The execution request failed.')
  return data as T
}
