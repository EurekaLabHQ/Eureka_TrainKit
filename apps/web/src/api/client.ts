import type {
  DatasetBuildResult,
  DatasetDetails,
  DatasetMetadata,
  EvaluationHistory,
  EvaluationResponse,
  ExperimentDetails,
  ExperimentSummary,
  HardwareReport,
  ModelInfo,
  ProjectInfo,
  RegistryEntry,
  TrainingJob,
  TrainingRunRequest,
} from '../types';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '/api';

export class ApiClientError extends Error {
  code: string;
  details?: Record<string, unknown>;

  constructor(payload: { code?: string; message?: string; details?: Record<string, unknown> }) {
    super(payload.message ?? 'Request failed');
    this.name = 'ApiClientError';
    this.code = payload.code ?? 'request_failed';
    this.details = payload.details;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData)) {
    headers.set('Content-Type', 'application/json');
  }
  const response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  const text = await response.text();
  let payload: unknown = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = { error: { code: 'invalid_response', message: text } };
    }
  }
  if (!response.ok) {
    const body = payload as {
      error?: { code?: string; message?: string; details?: Record<string, unknown> };
    };
    throw new ApiClientError(body.error ?? { code: 'http_error', message: response.statusText });
  }
  return payload as T;
}

function jsonBody(value: unknown): RequestInit {
  return { body: JSON.stringify(value) };
}

export const api = {
  health: () =>
    request<{ status: string; workspace: string; storage: Record<string, boolean> }>('/health'),
  project: () => request<ProjectInfo>('/project'),
  initializeProject: () =>
    request<ProjectInfo>('/project/init', { method: 'POST', ...jsonBody({}) }),
  hardware: () => request<HardwareReport>('/hardware'),
  listDatasets: () => request<DatasetMetadata[]>('/datasets'),
  importDatasetPath: (source: string, name?: string) =>
    request<{ dataset: DatasetMetadata }>('/datasets/import/path', {
      method: 'POST',
      ...jsonBody({ source, name }),
    }),
  importDatasetUpload: (file: File, name?: string) => {
    const body = new FormData();
    body.append('file', file);
    if (name) body.append('name', name);
    return request<{ dataset: DatasetMetadata }>('/datasets/import', { method: 'POST', body });
  },
  getDataset: (id: string) => request<DatasetDetails>(`/datasets/${encodeURIComponent(id)}`),
  validateDataset: (id: string) =>
    request<{
      valid: boolean;
      errors: Array<{ message: string }>;
      warnings: Array<{ message: string }>;
    }>(`/datasets/${encodeURIComponent(id)}/validate`),
  buildDataset: (payload: Record<string, unknown>) =>
    request<DatasetBuildResult>('/datasets/build', { method: 'POST', ...jsonBody(payload) }),
  listModels: () => request<ModelInfo[]>('/models'),
  registry: () => request<RegistryEntry[]>('/models/registry'),
  exportModel: (experimentId: string, checkpoint: string) =>
    request<{ output: string; source: string }>('/models/export', {
      method: 'POST',
      ...jsonBody({ experiment_id: experimentId, checkpoint }),
    }),
  startTraining: (payload: TrainingRunRequest) =>
    request<TrainingJob>('/training/runs', { method: 'POST', ...jsonBody(payload) }),
  listTrainingRuns: () => request<TrainingJob[]>('/training/runs'),
  getTrainingRun: (jobId: string) =>
    request<TrainingJob>(`/training/runs/${encodeURIComponent(jobId)}`),
  listExperiments: (status?: string) =>
    request<ExperimentSummary[]>(
      `/experiments${status ? `?status=${encodeURIComponent(status)}` : ''}`
    ),
  getExperiment: (id: string) =>
    request<ExperimentDetails>(`/experiments/${encodeURIComponent(id)}`),
  createExperiment: (config: Record<string, unknown>) =>
    request<ExperimentDetails>('/experiments', {
      method: 'POST',
      ...jsonBody({ config }),
    }),
  deleteExperiment: (id: string) =>
    request<{ deleted: boolean }>(`/experiments/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  generateReport: (id: string) =>
    request<{ report_artifact: string }>(`/experiments/${encodeURIComponent(id)}/reports`, {
      method: 'POST',
      ...jsonBody({}),
    }),
  evaluate: (experimentId: string, metrics?: string[]) =>
    request<EvaluationResponse>('/evaluation/runs', {
      method: 'POST',
      ...jsonBody({ experiment_id: experimentId, metrics }),
    }),
  evaluationHistory: (id: string) =>
    request<EvaluationHistory>(`/evaluation/${encodeURIComponent(id)}`),
};

export function trainingSocketUrl(jobId: string): string {
  const configured = import.meta.env.VITE_WS_URL as string | undefined;
  if (configured) {
    return `${configured.replace(/\/$/, '')}/events?job_id=${encodeURIComponent(jobId)}`;
  }
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}/ws/events?job_id=${encodeURIComponent(jobId)}`;
}

export function errorMessage(error: unknown): string {
  if (error instanceof ApiClientError) return `${error.code}: ${error.message}`;
  if (error instanceof Error) return error.message;
  return String(error);
}
