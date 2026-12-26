import { afterEach, describe, expect, it, vi } from 'vitest';
import { api } from './client';

function response(payload: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    statusText: status === 200 ? 'OK' : 'Error',
    text: vi.fn().mockResolvedValue(JSON.stringify(payload)),
  } as unknown as Response;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('API client', () => {
  it('returns real endpoint payloads', async () => {
    const payload = [{ dataset_id: 'dataset-1', name: 'records' }];
    const fetchMock = vi.fn().mockResolvedValue(response(payload));
    vi.stubGlobal('fetch', fetchMock);

    await expect(api.listDatasets()).resolves.toEqual(payload);
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it('surfaces structured backend errors', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          response({ error: { code: 'not_found', message: 'Experiment missing' } }, 404)
        )
    );

    await expect(api.getExperiment('missing')).rejects.toMatchObject({
      code: 'not_found',
      message: 'Experiment missing',
    });
  });
});

const cloudJob = {
  job_id: 'job-1',
  status: 'running',
  sandbox_id: 'sb-1',
  sandbox_status: 'running',
  provider: 'sandcovery',
  payer: null,
  estimated_cost_usd: null,
  estimated_vcpu_hours: 0.5,
  exit_code: null,
  timed_out: false,
  metrics: { accuracy: 0.9 },
  artifacts: [{ remote_path: '/out/model.bin', size_bytes: 2048 }],
  error: null,
  created_at: '2025-01-01T00:00:00Z',
  updated_at: '2025-01-01T00:01:00Z',
  sandbox_destroyed: false,
};

describe('cloud API client', () => {
  it('lists cloud jobs from a bare array', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response([cloudJob]));
    vi.stubGlobal('fetch', fetchMock);

    await expect(api.listCloudJobs()).resolves.toEqual([cloudJob]);
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining('/api/cloud/jobs'),
      expect.anything()
    );
  });

  it('tolerates a wrapped cloud job list envelope', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response({ jobs: [cloudJob] })));

    await expect(api.listCloudJobs()).resolves.toEqual([cloudJob]);
  });

  it('gets a cloud job from a bare status object', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response(cloudJob)));

    await expect(api.getCloudJob('job-1')).resolves.toEqual(cloudJob);
  });

  it('tolerates a wrapped cloud job envelope', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response({ job: cloudJob })));

    await expect(api.getCloudJob('job-1')).resolves.toEqual(cloudJob);
  });

  it('posts cancellations to the cancel endpoint', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({ ...cloudJob, status: 'cancelled' }));
    vi.stubGlobal('fetch', fetchMock);

    const result = await api.cancelCloudJob('job-1');
    expect(result.status).toBe('cancelled');
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toContain('/api/cloud/jobs/job-1/cancel');
    expect(init.method).toBe('POST');
  });

  it('resumes cloud jobs through the resume endpoint', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response(cloudJob));
    vi.stubGlobal('fetch', fetchMock);

    await api.resumeCloudJob('job-1');
    expect(fetchMock.mock.calls[0][0]).toContain('/api/cloud/jobs/job-1/resume');
  });

  it('creates cloud jobs and cloud training runs', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response(cloudJob));
    vi.stubGlobal('fetch', fetchMock);

    await api.createCloudJob({ name: 'demo', command: 'python train.py' });
    expect(fetchMock.mock.calls[0][0]).toContain('/api/cloud/jobs');
    expect(fetchMock.mock.calls[0][1].method).toBe('POST');

    await api.createCloudTraining({
      name: 'demo',
      dataset_id: 'ds-1',
      target_column: 'label',
      model: { name: 'mlp', framework: 'pytorch' },
      training: {},
      evaluation: { metrics: ['accuracy'] },
    });
    expect(fetchMock.mock.calls[1][0]).toContain('/api/cloud/training');
  });

  it('tolerates wrapped log event envelopes', async () => {
    const events = [{ stream: 'stdout', data: 'hello', timestamp: '2025-01-01T00:00:00Z' }];
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response({ logs: events })));

    await expect(api.getCloudJobLogs('job-1')).resolves.toEqual(events);
  });

  it('lists and downloads cloud job artifacts', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(response({ artifacts: cloudJob.artifacts }))
      .mockResolvedValueOnce(response({ downloaded: ['workspace/out/model.bin'] }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(api.getCloudJobArtifacts('job-1')).resolves.toEqual(cloudJob.artifacts);
    await expect(api.downloadCloudJobArtifacts('job-1')).resolves.toEqual([
      'workspace/out/model.bin',
    ]);
    expect(fetchMock.mock.calls[1][0]).toContain('/api/cloud/jobs/job-1/artifacts');
    expect(fetchMock.mock.calls[1][1].method).toBe('POST');
  });

  it('gets quota from bare and wrapped envelopes', async () => {
    const quota = {
      limits: {
        max_ttl_seconds: 3600,
        max_concurrent_jobs: 1,
        max_budget_vcpu_hours: 10,
        max_budget_usd: 0,
      },
      active_jobs: 1,
      max_concurrent_jobs: 1,
      reserved_vcpu_hours: 0.5,
    };
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(response(quota))
      .mockResolvedValueOnce(response({ quota }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(api.getCloudQuota()).resolves.toEqual(quota);
    await expect(api.getCloudQuota()).resolves.toEqual(quota);
  });

  it('rejects unrecognized response envelopes', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response({ unexpected: true })));

    await expect(api.listCloudJobs()).rejects.toMatchObject({ code: 'invalid_response' });
  });
});
