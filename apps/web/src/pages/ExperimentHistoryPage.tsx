import { useCallback, useEffect, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { api, errorMessage } from '../api/client';
import { useResource } from '../hooks/useResource';
import { formatDate } from '../format';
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

export default function ExperimentHistoryPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [selectedId, setSelectedId] = useState(searchParams.get('selected') ?? '');
  const [status, setStatus] = useState('');
  const [actionError, setActionError] = useState<string | null>(null);
  const [reporting, setReporting] = useState(false);
  const [reportArtifact, setReportArtifact] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const listLoader = useCallback(() => api.listExperiments(status || undefined), [status]);
  const list = useResource(listLoader);
  const detailsLoader = useCallback(
    () => (selectedId ? api.getExperiment(selectedId) : Promise.resolve(null)),
    [selectedId]
  );
  const details = useResource(detailsLoader);

  useEffect(() => {
    const requested = searchParams.get('selected');
    if (requested) setSelectedId(requested);
  }, [searchParams]);
  useEffect(() => {
    if (!selectedId && list.data?.length) {
      const id = list.data[0].id;
      setSelectedId(id);
      setSearchParams({ selected: id });
    }
  }, [list.data, selectedId, setSearchParams]);

  function select(id: string) {
    setSelectedId(id);
    setSearchParams({ selected: id });
    setActionError(null);
    setReportArtifact(null);
  }

  async function generateReport() {
    if (!selectedId) return;
    setReporting(true);
    setActionError(null);
    try {
      const result = await api.generateReport(selectedId);
      setReportArtifact(result.report_artifact);
      details.reload();
    } catch (reason) {
      setActionError(errorMessage(reason));
    } finally {
      setReporting(false);
    }
  }

  async function removeExperiment() {
    if (
      !selectedId ||
      !window.confirm(`Delete experiment ${selectedId}? Artifact files are not removed.`)
    )
      return;
    setDeleting(true);
    setActionError(null);
    try {
      await api.deleteExperiment(selectedId);
      setSelectedId('');
      setSearchParams({});
      list.reload();
    } catch (reason) {
      setActionError(errorMessage(reason));
    } finally {
      setDeleting(false);
    }
  }

  return (
    <div>
      <PageHeader
        title="Experiment History"
        description="Query persisted experiments, inspect configurations and runs, generate reproducibility reports, or remove metadata."
      />
      <div className="grid gap-6 xl:grid-cols-3">
        <Card>
          <CardHeader
            title="Experiments"
            description="SQLite history, newest first"
            action={
              <select
                value={status}
                onChange={(event) => setStatus(event.target.value)}
                className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-300"
              >
                <option value="">All statuses</option>
                {['pending', 'running', 'completed', 'failed', 'cancelled'].map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            }
          />
          <div className="p-5">
            {list.loading ? (
              <LoadingState label="Loading experiments..." />
            ) : list.error ? (
              <ErrorState message={list.error} onRetry={list.reload} />
            ) : list.data?.length ? (
              <div className="space-y-2">
                {list.data.map((experiment) => (
                  <button
                    type="button"
                    key={experiment.id}
                    onClick={() => select(experiment.id)}
                    className={`w-full rounded-lg border p-3 text-left transition ${selectedId === experiment.id ? 'border-cyan-700 bg-cyan-950/20' : 'border-slate-800 hover:border-slate-600'}`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <p className="font-medium text-slate-200">{experiment.name}</p>
                      <StatusBadge status={experiment.status} />
                    </div>
                    <p className="mt-2 font-mono text-xs text-slate-600">{experiment.id}</p>
                    <p className="mt-1 text-xs text-slate-500">
                      {formatDate(experiment.created_at)}
                    </p>
                  </button>
                ))}
              </div>
            ) : (
              <EmptyState
                title="No experiments found"
                description={
                  status
                    ? `No experiments have status ${status}.`
                    : 'Launch a training job to create the first experiment record.'
                }
                action={
                  <Link to="/pipeline" className={secondaryButtonClass}>
                    Configure training
                  </Link>
                }
              />
            )}
          </div>
        </Card>

        <Card className="xl:col-span-2">
          <CardHeader
            title="Experiment details"
            description={selectedId ? selectedId : 'Select an experiment'}
            action={
              selectedId ? (
                <div className="flex gap-2">
                  <Link to={`/evaluation?selected=${selectedId}`} className={secondaryButtonClass}>
                    Evaluate
                  </Link>
                  <button
                    type="button"
                    onClick={generateReport}
                    disabled={reporting}
                    className={secondaryButtonClass}
                  >
                    {reporting ? 'Reporting...' : 'Report'}
                  </button>
                  <button
                    type="button"
                    onClick={removeExperiment}
                    disabled={deleting}
                    className="rounded-md border border-red-800 px-3 py-2 text-sm text-red-300 hover:bg-red-950/30"
                  >
                    {deleting ? 'Deleting...' : 'Delete'}
                  </button>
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
            {reportArtifact && (
              <div className="mb-4 rounded-lg border border-emerald-800 bg-emerald-950/20 p-3 text-sm text-emerald-300">
                Report written to {reportArtifact}
              </div>
            )}
            {!selectedId ? (
              <EmptyState
                title="Select an experiment"
                description="Details, metrics, runs, logs, and associations are loaded from the core manager."
              />
            ) : details.loading ? (
              <LoadingState label="Loading experiment details..." />
            ) : details.error ? (
              <ErrorState message={details.error} onRetry={details.reload} />
            ) : details.data ? (
              <div className="space-y-6">
                <div>
                  <div className="flex items-center gap-3">
                    <h2 className="text-lg font-semibold text-slate-100">{details.data.name}</h2>
                    <StatusBadge status={details.data.status} />
                  </div>
                  <p className="mt-2 text-sm text-slate-400">
                    {details.data.description || 'No description'}
                  </p>
                  <p className="mt-2 text-xs text-slate-500">
                    Created {formatDate(details.data.created_at)} | Updated{' '}
                    {formatDate(details.data.updated_at)}
                  </p>
                </div>
                <div>
                  <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Metrics
                  </h3>
                  {Object.keys(details.data.metrics).length ? (
                    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                      {Object.entries(details.data.metrics).map(([name, value]) => (
                        <MetricCard key={name} label={name} value={value} />
                      ))}
                    </div>
                  ) : (
                    <p className="text-sm text-slate-500">No metrics recorded.</p>
                  )}
                </div>
                <div>
                  <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Runs
                  </h3>
                  {details.data.runs.length ? (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="text-slate-500">
                          <tr>
                            <th className="pb-2">Run</th>
                            <th className="pb-2">Status</th>
                            <th className="pb-2">Started</th>
                            <th className="pb-2">Error</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800">
                          {details.data.runs.map((run) => (
                            <tr key={run.id}>
                              <td className="py-2 font-mono text-slate-400">
                                {run.id.slice(0, 8)}
                              </td>
                              <td className="py-2">
                                <StatusBadge status={run.status} />
                              </td>
                              <td className="py-2 text-slate-500">{formatDate(run.started_at)}</td>
                              <td className="py-2 text-red-300">{run.error ?? '-'}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <p className="text-sm text-slate-500">No runs recorded.</p>
                  )}
                </div>
                <div className="grid gap-4 sm:grid-cols-2">
                  <div className="rounded-lg border border-slate-800 p-4 text-sm">
                    <p className="text-slate-400">Dataset associations</p>
                    <p className="mt-2 text-xl font-semibold text-slate-100">
                      {details.data.datasets.length}
                    </p>
                  </div>
                  <div className="rounded-lg border border-slate-800 p-4 text-sm">
                    <p className="text-slate-400">Checkpoint associations</p>
                    <p className="mt-2 text-xl font-semibold text-slate-100">
                      {details.data.checkpoints.length}
                    </p>
                  </div>
                </div>
                <div>
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Validated configuration
                  </h3>
                  <pre className="max-h-80 overflow-auto rounded-lg bg-slate-950 p-4 font-mono text-xs leading-5 text-slate-300">
                    {JSON.stringify(details.data.config, null, 2)}
                  </pre>
                </div>
                {details.data.logs.length > 0 && (
                  <div>
                    <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Recent logs
                    </h3>
                    <div className="max-h-64 space-y-2 overflow-y-auto">
                      {details.data.logs
                        .slice(-20)
                        .reverse()
                        .map((log, index) => (
                          <div key={index} className="rounded-md bg-slate-950/60 p-3 text-xs">
                            <span className="text-slate-500">{log.level}</span>
                            <p className="mt-1 text-slate-300">{log.message}</p>
                          </div>
                        ))}
                    </div>
                  </div>
                )}
              </div>
            ) : null}
          </div>
        </Card>
      </div>
    </div>
  );
}
