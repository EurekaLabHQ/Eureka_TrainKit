export interface ProjectInfo {
  name: string;
  workspace: string;
  health: Record<string, boolean>;
  counts: { experiments: number; datasets: number; runs: number };
  recent_experiments: ExperimentSummary[];
}

export interface DatasetMetadata {
  dataset_id: string;
  name: string;
  format: string;
  source_path: string;
  original_path: string;
  raw_path: string;
  record_count: number;
  file_count: number;
  size_bytes: number;
  fields: string[];
  field_types: Record<string, string>;
  labels: Record<string, number>;
  versions: string[];
  validation: { valid: boolean; record_count: number; file_count: number };
}

export interface DatasetInspection {
  valid: boolean;
  fields: string[];
  field_types: Record<string, string>;
  labels: Record<string, number>;
  preview: Array<Record<string, unknown>>;
  errors: Array<{ code: string; message: string }>;
  warnings: Array<{ code: string; message: string }>;
}

export interface DatasetDetails {
  dataset: DatasetMetadata;
  inspection: DatasetInspection;
}

export interface DatasetBuildResult {
  train: Array<Record<string, unknown>>;
  validation: Array<Record<string, unknown>>;
  test: Array<Record<string, unknown>>;
  version: { version_id: string; random_state: number | null; root: string | null };
  integrity: { valid: boolean };
  leakage: { valid: boolean };
  metadata: Record<string, unknown>;
}

export interface ModelInfo {
  name: string;
  framework: string;
  extra: string;
  task: string;
}

export interface HardwareInfo {
  device: string;
  available: boolean;
  backend: string;
  memory_available: number | null;
  name?: string;
  error?: string;
}

export interface HardwareReport extends HardwareInfo {
  devices: Record<string, HardwareInfo>;
  selected: HardwareInfo;
  pytorch_available: boolean;
  pytorch_version: string | null;
}

export interface ExperimentSummary {
  id: string;
  name: string;
  description: string;
  status: string;
  created_at: string;
  updated_at: string;
  config?: Record<string, unknown>;
}

export interface ExperimentRun {
  id: string;
  experiment_id: string;
  status: string;
  metrics: Record<string, unknown>;
  started_at: string;
  finished_at: string | null;
  error: string | null;
}

export interface ExperimentDetails extends ExperimentSummary {
  metrics: Record<string, unknown>;
  metric_history: Array<{ name: string; value: unknown; created_at: string }>;
  runs: ExperimentRun[];
  logs: Array<{ level: string; message: string; data?: unknown }>;
  datasets: Array<Record<string, unknown>>;
  checkpoints: Array<Record<string, unknown>>;
}

export interface TrainingJob {
  job_id: string;
  name: string;
  model: string;
  dataset: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  experiment_id: string | null;
  run_id: string | null;
  metrics: Record<string, unknown>;
  error: ApiErrorPayload | null;
}

export interface TrainingEvent {
  event_type: string;
  epoch?: number | null;
  step?: number | null;
  metrics?: Record<string, number>;
  details?: Record<string, unknown>;
  timestamp?: string;
  experiment_id?: string;
  run_id?: string;
  error?: ApiErrorPayload;
}

export interface ApiErrorPayload {
  code: string;
  message: string;
  stage?: string | null;
  details?: Record<string, unknown>;
}

export interface EvaluationResponse {
  experiment_id: string;
  run_id: string;
  resumed_from: string | null;
  metrics: Record<string, unknown>;
  evaluation: EvaluationReport;
  training: {
    history: Array<Record<string, unknown>>;
    events: TrainingEvent[];
    checkpoints: string[];
    epochs: number;
    steps: number;
  };
}

export type EvaluationLabel = string | number | boolean | null;

export interface EvaluationReport {
  average?: string | null;
  labels?: EvaluationLabel[];
  confusion_matrix?: number[][] | null;
  per_class?: Record<string, Record<string, number>> | null;
  [key: string]: unknown;
}

export interface EvaluationHistory {
  experiment_id: string;
  metrics: Record<string, unknown>;
  metric_history: Array<{ name: string; value: unknown; created_at: string }>;
  runs: ExperimentRun[];
}

export interface RegistryEntry {
  experiment_id: string;
  experiment_name: string;
  experiment_status: string;
  model: string | null;
  framework: string | null;
  checkpoint: string;
  path: string;
  epoch: number | null;
  step: number | null;
  created_at: string | null;
}

export interface TrainingRunRequest {
  name: string;
  dataset_id: string;
  target_column: string;
  model: { name: string; framework: string };
  training: Record<string, unknown>;
  evaluation: { metrics: string[] };
  hardware?: { device: string };
}

// ---------------------------------------------------------------------------
// Provider-neutral cloud execution types (mirrors trainkit.cloud.models).
// ---------------------------------------------------------------------------

export type CloudJobStatusName =
  'queued' | 'creating' | 'running' | 'completed' | 'failed' | 'cancelled' | string;

export interface CloudResourceConfig {
  sandbox_size: string;
  ttl_seconds: number;
  execution_timeout_seconds: number;
  cpu_cores?: number | null;
  memory_gib?: number | null;
  image?: string;
  provider_order?: string[];
  provider_only?: string[];
  provider_ignore?: string[];
  provider_sort?: 'price' | 'latency' | 'uptime' | null;
  allow_fallbacks?: boolean;
  egress_mode?: 'deny_all' | 'allow_all' | 'allowlist' | string;
  egress_destinations?: string[];
  setup_commands?: string[];
  free_hours_only?: boolean;
  allow_paid?: boolean;
  allow_personal_credentials?: boolean;
  personal_credentials_confirmed?: boolean;
  cost_confirmed?: boolean;
  budget_vcpu_hours?: number;
  budget_usd?: number;
  max_artifact_bytes?: number;
}

/** Provider-neutral cloud job description (create/resume payload). */
export interface CloudJob {
  job_id?: string;
  name: string;
  command: string;
  config?: Partial<CloudResourceConfig>;
  files?: Array<{ local_path: string; remote_path: string }>;
  artifacts?: Array<{ remote_path: string; is_directory?: boolean }>;
  resume_from?: string | null;
}

/** Serializable job + provider status; never contains credentials. */
export interface CloudJobCreate {
  name: string;
  command: string;
  resource?: Partial<CloudResourceConfig>;
  /** Backwards-compatible alias accepted by the API. */
  config?: Partial<CloudResourceConfig>;
  allow_dependency_install?: boolean;
}

export interface CloudJobStatus {
  job_id: string;
  status: CloudJobStatusName;
  sandbox_id: string | null;
  sandbox_status: string | null;
  provider: string | null;
  payer: string | null;
  estimated_cost_usd: number | null;
  estimated_vcpu_hours: number;
  exit_code: number | null;
  timed_out: boolean;
  metrics: Record<string, unknown>;
  artifacts: Array<Record<string, unknown>>;
  error: ApiErrorPayload | null;
  created_at: string;
  updated_at: string;
  sandbox_destroyed: boolean;
}

/** A redacted stdout/stderr/system event from a cloud command. */
export interface CloudLogEvent {
  stream: 'stdout' | 'stderr' | 'system' | string;
  data: string;
  timestamp: string;
}

export interface CloudLimits {
  max_ttl_seconds: number;
  max_concurrent_jobs: number;
  max_budget_vcpu_hours: number;
  max_budget_usd: number;
}

export interface CloudQuota {
  limits: CloudLimits;
  active_jobs: number;
  max_concurrent_jobs: number;
  reserved_vcpu_hours: number;
  jobs?: CloudJobStatus[];
}
