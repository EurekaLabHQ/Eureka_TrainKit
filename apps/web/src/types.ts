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
  evaluation: {
    metrics?: Record<string, unknown>;
    details?: Record<string, unknown>;
    average?: string;
    labels?: string[];
    confusion_matrix?: number[][];
    per_class?: Record<string, Record<string, number>>;
    [key: string]: unknown;
  };
  training: {
    history: Array<Record<string, unknown>>;
    events: TrainingEvent[];
    checkpoints: string[];
    epochs: number;
    steps: number;
  };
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
