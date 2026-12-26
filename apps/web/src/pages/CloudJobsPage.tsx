import { useCallback, useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { api, errorMessage } from '../api/client';
import { useResource } from '../hooks/useResource';
import { formatBytes, formatDate } from '../format';
import type { CloudJobStatus } from '../types';
import {
  Card,
  CardHeader,
  EmptyState,
  ErrorState,
  LoadingState,
  MetricCard,
  PageHeader,
  StatusBadge,
  secondaryButtonClass,
} from '../components/ui';

const ACTIVE_STATUSES = new Set(['queued', 'creating', 'running']);
const RESUMABLE_STATUSES = new Set(['failed', 'cancelled']);

export default function CloudJobsPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [selectedId, setSelectedId] = useState(searchParams.get('selected') ?? '');
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [acting, setActing] = useState(false);
  const [downloading, setDownloading] = useState(false);

  const listLoader = useCallback(() => api.listCloudJobs(), []);
  const list = useResource(listLoader);
  const quotaLoader = useCallback(() => api.getCloudQuota(), []);
  const quota = useResource(quotaLoader);
  const detailsLoader = useCallback(
    () => (selectedId ? api.getCloudJob(selectedId) : Promise.resolve(null)),
    [selectedId]
  );
  const details = useResource(detailsLoader);
  const logsLoader = useCallback(
    () => (selectedId ? api.getCloudJobLogs(selectedId) : Promise.resolve([])),
    [selectedId]
  );
  const logs = useResource(logsLoader);

  useEffect(() => {
    const requested = searchParams.get('selected');
    if (requested) setSelectedId(requested);
  }, [searchParams]);

  useEffect(() => {
    if (!selectedId && list.data?.length) {
      const id = list.data[0].job_id;
      setSelectedId(id);
      setSearchParams({ selected: id });
    }
  }, [list.data, selectedId, setSearchParams]);

  function select(id: string) {
    setSelectedId(id);
    setSearchParams({ selected: id });
    setActionError(null);
    setNotice(null);
  }

  function refreshAll() {
    list.reload();
    quota.reload();
    details.reload();
    logs.reload();
  }

  async function runAction(action: () => Promise<CloudJobStatus>, successMessage: string) {
    if (!selectedId) return;
    setActing(true);
    setActionError(null);
    setNotice(null);
    try {
      await action();
      setNotice(successMessage);
      refreshAll();
    } catch (reason) {
      setActionError(errorMessage(reason));
    } finally {
      setActing(false);
    }
  }

  function cancelJob() {
    if (
      !selectedId ||
      !window.confirm(`Cancel cloud job ${selectedId}? The remote sandbox will be destroyed.`)
    )
      return;
    runAction(() => api.cancelCloudJob(selectedId), 'Cloud job cancelled.');
  }

  function resumeJob() {
    runAction(() => api.resumeCloudJob(selectedId), 'Cloud job resumed.');
  }

  async function downloadArtifacts() {
    if (!selectedId) return;
    setDownloading(true);
    setActionError(null);
    setNotice(null);
    try {
      const paths = await api.downloadCloudJobArtifacts(selectedId);
      setNotice(
        paths.length
          ? `Downloaded artifacts: ${paths.join(', ')}`
          : 'Artifact download finished with no files.'
      );
      details.reload();
    } catch (reason) {
      setActionError(errorMessage(reason));
    } finally {
      setDownloading(false);
    }
  }

  const job: CloudJobStatus | null = details.data;
  const canCancel = !!job && ACTIVE_STATUSES.has(job.status);
  const canResume = !!job && RESUMABLE_STATUSES.has(job.status);

  return (
    <div>
      <PageHeader
        title="Cloud Jobs"
        description="Run provider-neutral workloads on ephemeral cloud sandboxes. Inspect job status, metrics, logs, and artifacts, or cancel and resume jobs."
        actions={
          <button type="button" onClick={refreshAll} className={secondaryButtonClass}>
            Refresh
          </button>
        }
      />

      <div className="mb-6">
        <Card>
          <CardHeader
            title="Cloud quota"
            description="Service-wide limits and currently reserved capacity"
          />
          <div className="p-5">
            {quota.loading ? (
              <LoadingState label="Loading cloud quota..." />
            ) : quota.error ? (
              <ErrorState message={quota.error} onRetry={quota.reload} />
            ) : quota.data ? (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <MetricCard label="Active jobs" value={quota.data.active_jobs} />
                <MetricCard
                  label="Max concurrent jobs"
                  value={quota.data.max_concurrent_jobs}
                />
                <MetricCard
                  label="Reserved vCPU hours"
                  value={Number(quota.data.reserved_vcpu_hours).toFixed(2)}
                />
                <MetricCard
                  label="Max budget (vCPU hours)"
                  value={quota.data.limits?.max_budget_vcpu_hours ?? '-'}
                />
              </div>
            ) : null}
          </div>
        </Card>
      </div>

      <div className="grid gap-6 xl:grid-cols-3">
        <Card>
          <CardHeader
            title="Cloud jobs"
            description="Persisted job statuses, newest first"
            action={
              <button
                type="button"
                onClick={refreshAll}
                className="rounded-md border border-slate-700 px-2 py-1 text-xs text-slate-300 hover:bg-slate-800"
              >
                Refresh
              </button>
            }
          />
          <div className="p-5">
            {list.loading ? (
              <LoadingState label="Loading cloud jobs..." />
            ) : list.error ? (
              <ErrorState message={list.error} onRetry={list.reload} />
            ) : list.data?.length ? (
              <div className="space-y-2">
                {list.data.map((item) => (
                  <button
                    type="button"
                    key={item.job_id}
                    onClick={() => select(item.job_id)}
                    className={`w-full rounded-lg border p-3 text-left transition ${selectedId === item.job_id ? 'border-cyan-700 bg-cyan-950/20' : 'border-slate-800 hover:border-slate-600'}`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <p className="font-mono text-sm text-slate-200">
                        {item.job_id.slice(0, 8)}
                      </p>
                      <StatusBadge status={item.status} />
                    </div>
                    <p className="mt-2 text-xs text-slate-500">
                      {item.provider ?? 'no provider'} | {formatDate(item.created_at)}
                    </p>
                  </button>
                ))}
              </div>
            ) : (
              <EmptyState
                title="No cloud jobs found"
                description="Submit a cloud job or cloud training run to see it listed here."
              />
            )}
          </div>
        </Card>

        <Card className="xl:col-span-2">
          <CardHeader
            title="Job details"
            description={selectedId || 'Select a cloud job'}
            action={
              selectedId ? (
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={refreshAll}
                    disabled={acting}
                    className={secondaryButtonClass}
                  >
                    Refresh
                  </button>
                  {canResume && (
                    <button
                      type="button"
                      onClick={resumeJob}
                      disabled={acting}
                      className={secondaryButtonClass}
                    >
                      {acting ? 'Working...' : 'Resume'}
                    </button>
                  )}
                  {canCancel && (
                    <button
                      type="button"
                      onClick={cancelJob}
                      disabled={acting}
                      className="rounded-md border border-red-800 px-3 py-2 text-sm text-red-300 hover:bg-red-950/30 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      {acting ? 'Working...' : 'Cancel'}
                    </button>
                  )}
                </div>
              ) : undefined
            }
          />
          <div className="p-5">
            {actionError && (
              <div className="mb-4">
                <ErrorState message={actionError} />
              </div>
            )}
            {notice && (
              <div className="mb-4 rounded-lg border border-emerald-800 bg-emerald-950/20 p-3 text-sm text-emerald-300">
                {notice}
              </div>
            )}
            {!selectedId ? (
              <EmptyState
                title="Select a cloud job"
                description="Status, provider, metrics, logs, and artifacts are loaded from the cloud service."
              />
            ) : details.loading ? (
              <LoadingState label="Loading cloud job details..." />
            ) : details.error ? (
              <ErrorState message={details.error} onRetry={details.reload} />
            ) : job ? (
              <div className="space-y-6">
                <div>
                  <div className="flex flex-wrap items-center gap-3">
                    <h2 className="font-mono text-lg font-semibold text-slate-100">
                      {job.job_id}
                    </h2>
                    <StatusBadge status={job.status} />
                  </div>
                  <p className="mt-2 text-xs text-slate-500">
                    Created {formatDate(job.created_at)} | Updated {formatDate(job.updated_at)}
                  </p>
                  {job.error && (
                    <div className="mt-3 rounded-lg border border-red-900/70 bg-red-950/30 p-3 text-sm text-red-200">
                      <p className="font-medium">{job.error.code ?? 'cloud_error'}</p>
                      <p className="mt-1 break-words text-red-300">{job.error.message}</p>
                    </div>
                  )}
                </div>

                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  <MetricCard label="Provider" value={job.provider ?? '-'} />
                  <MetricCard label="Payer" value={job.payer ?? '-'} />
                  <MetricCard label="Sandbox" value={job.sandbox_id ?? '-'} />
                  <MetricCard label="Sandbox status" value={job.sandbox_status ?? '-'} />
                  <MetricCard
                    label="Estimated cost (USD)"
                    value={
                      job.estimated_cost_usd === null ? '-' : `$${job.estimated_cost_usd}`
                    }
                  />
                  <MetricCard
                    label="Estimated vCPU hours"
                    value={Number(job.estimated_vcpu_hours).toFixed(2)}
                  />
                  <MetricCard label="Exit code" value={job.exit_code} />
                  <MetricCard label="Timed out" value={job.timed_out ? 'yes' : 'no'} />
                  <MetricCard
                    label="Sandbox destroyed"
                    value={job.sandbox_destroyed ? 'yes' : 'no'}
                  />
                </div>

                <div>
                  <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Metrics
                  </h3>
                  {Object.keys(job.metrics ?? {}).length ? (
                    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                      {Object.entries(job.metrics).map(([name, value]) => (
                        <MetricCard key={name} label={name} value={value} />
                      ))}
                    </div>
                  ) : (
                    <p className="text-sm text-slate-500">No metrics recorded.</p>
                  )}
                </div>

                <div>
                  <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Artifacts
                  </h3>
                  {job.artifacts?.length ? (
                    <>
                      <ul className="space-y-2">
                        {job.artifacts.map((artifact, index) => {
                          const name =
                            typeof artifact['remote_path'] === 'string'
                              ? artifact['remote_path']
                              : typeof artifact['path'] === 'string'
                                ? artifact['path']
                                : `artifact-${index + 1}`;
                          const size =
                            typeof artifact['size_bytes'] === 'number'
                              ? formatBytes(artifact['size_bytes'] as number)
                              : null;
                          return (
                            <li
                              key={index}
                              className="flex items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/40 px-3 py-2 text-sm"
                            >
                              <span className="break-all font-mono text-xs text-slate-300">
                                {name}
                              </span>
                              {size && <span className="text-xs text-slate-500">{size}</span>}
                            </li>
                          );
                        })}
                      </ul>
                      <button
                        type="button"
                        onClick={downloadArtifacts}
                        disabled={downloading}
                        className={`mt-3 ${secondaryButtonClass}`}
                      >
                        {downloading ? 'Downloading...' : 'Download artifacts'}
                      </button>
                    </>
                  ) : (
                    <p className="text-sm text-slate-500">No artifacts recorded.</p>
                  )}
                </div>

                <div>
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Logs
                  </h3>
                  {logs.loading ? (
                    <LoadingState label="Loading cloud logs..." />
                  ) : logs.error ? (
                    <ErrorState message={logs.error} onRetry={logs.reload} />
                  ) : logs.data?.length ? (
                    <div className="max-h-80 space-y-2 overflow-y-auto">
                      {logs.data.map((event, index) => (
                        <div key={index} className="rounded-md bg-slate-950/60 p-3 text-xs">
                          <div className="flex items-center justify-between gap-2">
                            <span
                              className={`font-medium ${
                                event.stream === 'stderr'
                                  ? 'text-red-300'
                                  : event.stream === 'system'
                                    ? 'text-amber-300'
                                    : 'text-cyan-300'
                              }`}
                            >
                              {event.stream}
                            </span>
                            <span className="text-slate-600">{formatDate(event.timestamp)}</span>
                          </div>
                          <pre className="mt-1 whitespace-pre-wrap break-words font-mono text-slate-300">
                            {event.data}
                          </pre>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="text-sm text-slate-500">No log events recorded.</p>
                  )}
                </div>
              </div>
            ) : null}
          </div>
        </Card>
      </div>
    </div>
  );
}
