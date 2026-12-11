export type Source = 'recorded_actual_model' | 'actual_running_model' | 'controlled_privacy_fixture' |
  'synthetic_simulation' | 'mathematical_illustration' | 'unavailable'
export type Metrics = {
  training_loss: number | null; validation_loss: number | null; preference_accuracy: number | null
  original_uplink_bytes: number | null; transmitted_uplink_bytes: number | null
  compression_ratio: number | null; reduction_percent: number | null
  overall_sparsity_percent: number | null; elapsed_seconds: number | null
}
export type HeldOut = {
  reward_margin: number | null; evaluated_pairs: number | null; evaluated_examples: number | null
  evaluated_tokens: number | null; tie_count: number | null
  chosen_reward: number | null; rejected_reward: number | null
}
export type Event = {
  round: number; event_type: string; status: string; clients_completed: number; trainable_parameters: number | null
  metrics: Metrics; held_out: HeldOut; processed_examples_by_client: Record<string, number | null> | null
  recorded_optimizer_steps: number; round_optimizer_steps: number | null
  aggregation_max_abs_reference_error: number | null
}
export type Configuration = {
  training_method: 'sft' | 'dpo' | 'simulation'; model: string; model_revision: string; dataset: string; dataset_revision: string
  expected_roster: string[]; num_clients: number; rounds: number; assigned_examples: Record<string, number>
  aggregation_weights: Record<string, number>; learning_rate: number|null; seed: number; beta: number | null
  max_sequence_length: number|null; transport: string; device: string; dp_enabled: boolean; masking_enabled: boolean
  initial_adapter: { sha256: string } | null
  reference_sha256: string | null; optimizer_steps_per_client_round: number
}
export type Adapter = {
  schema_version: number; tensors: number; parameters: number; dtype: string
  sha256: string; rank: number; alpha: number; dropout: number; targets: string[]
  tensor_schema?: {name:string; shape:number[]; dtype:string}[]
}
export type Approved = {
  profile: string; peak_cuda_allocated_bytes: number | null; max_abs_aggregation_error: number
  base_parameters: number | null; reference_sha256: string|null; frozen_base_sha256: string|null
  initial_adapter_tensor_sha256:string|null; environment:Record<string,string|null>; plan:Record<string,string|number>
}
export type Run = {
  id: string; source: Source; status: 'completed'|'failed'; execution_mode: string; config: Configuration
  rounds_completed: number; steps: number; baseline_verified: boolean; events: Event[]
  approved: Approved | null; adapter: Adapter | null; artifacts: {id: string; path: string; bytes: number}[]
  failure_code: string | null
}
export type Comparison = {
  fp32_run: string; adaptive_run: string; fp32_bytes: number; adaptive_bytes: number
  ratio: number; reduction: number; source_paths: string[]
}
export type Capability = {id: string; label: string; state: string; source: Source; description: string; provenance: string | null}
export type Overview = {
  runs: Run[]; completed: number; steps: number; comparison: Comparison | null; issues: string[];
  capabilities: Capability[]; fixture: {source: Source; path: string; observations: Record<string,string>} | null
}
export type Resources = {logical_cpus: number | null; memory_available_bytes: number; memory_total_bytes: number; gpu_utilization_percent: number | null}
