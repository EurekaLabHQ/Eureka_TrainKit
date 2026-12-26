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
