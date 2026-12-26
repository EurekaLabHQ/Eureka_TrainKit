import type {
  CloudJobCreate,
  CloudJobStatus,
  CloudLogEvent,
  CloudQuota,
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

// ---------------------------------------------------------------------------
// Response-envelope tolerance for the cloud endpoints.
//
// Existing TrainKit endpoints return bare JSON arrays for collections and bare
// objects for single resources (with a few `{ "dataset": ... }` style wrappers).
// The cloud contract under /api/cloud/* may adopt either style, so every cloud
// method normalizes the payload before it reaches the UI.
// ---------------------------------------------------------------------------

function asRecord(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function invalidEnvelope(what: string): ApiClientError {
  return new ApiClientError({
    code: 'invalid_response',
    message: `Unexpected ${what} response envelope from the cloud API`,
  });
}

/** Accept a bare array or an object wrapping the array under a known key. */
function unwrapList<T>(payload: unknown, keys: string[], what: string): T[] {
  if (Array.isArray(payload)) return payload as T[];
  const record = asRecord(payload);
  if (record) {
    for (const key of keys) {
      if (Array.isArray(record[key])) return record[key] as T[];
    }
  }
  throw invalidEnvelope(what);
}

/**
 * Accept a bare object or an object wrapping it under a known key.
 * `isSelf` detects the bare shape first so envelope keys that collide with
 * real fields (e.g. the `status` string on CloudJobStatus) are not misread.
 */
function unwrapObject<T>(
  payload: unknown,
  keys: string[],
  what: string,
  isSelf: (record: Record<string, unknown>) => boolean
): T {
  const record = asRecord(payload);
  if (!record) throw invalidEnvelope(what);
  if (isSelf(record)) return payload as T;
  for (const key of keys) {
    const nested = record[key];
    if (nested !== null && typeof nested === 'object' && !Array.isArray(nested)) {
      return nested as T;
    }
  }
  throw invalidEnvelope(what);
}

function isCloudJobStatus(record: Record<string, unknown>): boolean {
  return typeof record['job_id'] === 'string' || typeof record['status'] === 'string';
}

function unwrapCloudJobStatus(payload: unknown): CloudJobStatus {
  return unwrapObject<CloudJobStatus>(
    payload,
    ['job', 'data', 'item', 'status', 'result'],
    'cloud job',
    isCloudJobStatus
  );
}

function toPathString(item: unknown): string {
  if (typeof item === 'string') return item;
  const record = asRecord(item);
  if (record && typeof record['path'] === 'string') return record['path'];
  return String(item);
}

/** Accept a bare array of paths or an object wrapping them under a known key. */
function unwrapPathList(payload: unknown, keys: string[], what: string): string[] {
  if (Array.isArray(payload)) return payload.map(toPathString);
  const record = asRecord(payload);
  if (record) {
    for (const key of keys) {
      if (Array.isArray(record[key])) return (record[key] as unknown[]).map(toPathString);
    }
  }
  throw invalidEnvelope(what);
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

  // -- Cloud execution jobs (provider-neutral, see trainkit.cloud) ----------

  listCloudJobs: async () =>
    unwrapList<CloudJobStatus>(
      await request<unknown>('/cloud/jobs'),
      ['jobs', 'items', 'data'],
      'cloud job list'
    ),
  getCloudJob: async (jobId: string) =>
    unwrapCloudJobStatus(await request<unknown>(`/cloud/jobs/${encodeURIComponent(jobId)}`)),
  createCloudJob: async (payload: CloudJobCreate) =>
    unwrapCloudJobStatus(
      await request<unknown>('/cloud/jobs', { method: 'POST', ...jsonBody(payload) })
    ),
  createCloudTraining: async (payload: TrainingRunRequest) =>
    unwrapCloudJobStatus(
      await request<unknown>('/cloud/training', { method: 'POST', ...jsonBody(payload) })
    ),
  cancelCloudJob: async (jobId: string) =>
    unwrapCloudJobStatus(
      await request<unknown>(`/cloud/jobs/${encodeURIComponent(jobId)}/cancel`, {
        method: 'POST',
        ...jsonBody({}),
      })
    ),
  resumeCloudJob: async (jobId: string) =>
    unwrapCloudJobStatus(
      await request<unknown>(`/cloud/jobs/${encodeURIComponent(jobId)}/resume`, {
        method: 'POST',
        ...jsonBody({}),
      })
    ),
  getCloudJobLogs: async (jobId: string) =>
    unwrapList<CloudLogEvent>(
      await request<unknown>(`/cloud/jobs/${encodeURIComponent(jobId)}/logs`),
      ['logs', 'events', 'items', 'data'],
      'cloud log'
    ),
  getCloudJobArtifacts: async (jobId: string) =>
    unwrapList<Record<string, unknown>>(
      await request<unknown>(`/cloud/jobs/${encodeURIComponent(jobId)}/artifacts`),
      ['artifacts', 'files', 'items', 'data'],
      'cloud artifact list'
    ),
  downloadCloudJobArtifacts: async (jobId: string) =>
    unwrapPathList(
      await request<unknown>(`/cloud/jobs/${encodeURIComponent(jobId)}/artifacts`, {
        method: 'POST',
        ...jsonBody({}),
      }),
      ['downloaded', 'artifacts', 'files', 'paths', 'items', 'data'],
      'cloud artifact download'
    ),
  getCloudQuota: async () =>
    unwrapObject<CloudQuota>(
      await request<unknown>('/cloud/quota'),
      ['quota', 'data'],
      'cloud quota',
      (record) =>
        'limits' in record || 'active_jobs' in record || 'max_concurrent_jobs' in record
    ),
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
