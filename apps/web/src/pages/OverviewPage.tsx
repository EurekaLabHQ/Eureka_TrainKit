import { useCallback } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../api/client';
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

export default function OverviewPage() {
  const loader = useCallback(async () => {
    const [project, experiments, datasets, hardware] = await Promise.all([
      api.project(),
      api.listExperiments(),
      api.listDatasets(),
      api.hardware(),
    ]);
    return { project, experiments, datasets, hardware };
  }, []);
  const resource = useResource(loader);

  if (resource.loading) return <LoadingState label="Loading workspace overview..." />;
  if (resource.error) return <ErrorState message={resource.error} onRetry={resource.reload} />;
  if (!resource.data) return null;

  const { project, experiments, datasets, hardware } = resource.data;
  return (
    <div>
      <PageHeader
        title="Overview"
        description="A live view of your local TrainKit workspace, datasets, experiments, and runtime capabilities."
        actions={
          <Link to="/pipeline" className={secondaryButtonClass}>
            Configure a training run
          </Link>
        }
      />

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard label="Experiments" value={project.counts.experiments} />
        <MetricCard label="Datasets" value={project.counts.datasets} />
        <MetricCard label="Recorded runs" value={project.counts.runs} />
        <MetricCard label="Selected device" value={hardware.selected.device} />
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader
            title="Recent experiments"
            description="Persisted SQLite records, newest first"
            action={
              <Link to="/experiments" className="text-xs text-cyan-400 hover:text-cyan-300">
                View history
              </Link>
            }
          />
          <div className="p-5">
            {experiments.length === 0 ? (
              <EmptyState
                title="No experiments yet"
                description="Import a dataset and launch a real training job from Pipeline Configuration."
                action={
                  <Link to="/pipeline" className={secondaryButtonClass}>
                    Open Pipeline Configuration
                  </Link>
                }
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="text-xs uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="pb-3">Experiment</th>
                      <th className="pb-3">Status</th>
                      <th className="pb-3">Created</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {experiments.slice(0, 6).map((experiment) => (
                      <tr key={experiment.id}>
                        <td className="py-3">
                          <Link
                            to={`/experiments?selected=${experiment.id}`}
                            className="font-medium text-slate-200 hover:text-cyan-300"
                          >
                            {experiment.name}
                          </Link>
                          <p className="mt-1 font-mono text-xs text-slate-600">
                            {experiment.id.slice(0, 8)}
                          </p>
                        </td>
                        <td className="py-3">
                          <StatusBadge status={experiment.status} />
                        </td>
                        <td className="py-3 text-slate-400">{formatDate(experiment.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </Card>

        <Card>
          <CardHeader title="Workspace" description="Local-first storage and runtime" />
          <div className="space-y-4 p-5 text-sm">
            <div>
              <p className="text-xs uppercase tracking-wide text-slate-500">Workspace path</p>
              <p className="mt-1 break-all font-mono text-xs text-slate-300">{project.workspace}</p>
            </div>
            <div>
              <p className="text-xs uppercase tracking-wide text-slate-500">Storage health</p>
              <div className="mt-2 flex flex-wrap gap-2">
                {Object.entries(project.health).map(([name, healthy]) => (
                  <span
                    key={name}
                    className={`rounded-full border px-2 py-1 text-xs ${healthy ? 'border-emerald-800 text-emerald-300' : 'border-red-800 text-red-300'}`}
                  >
                    {name}: {healthy ? 'ok' : 'failed'}
                  </span>
                ))}
              </div>
            </div>
            <div>
              <p className="text-xs uppercase tracking-wide text-slate-500">Runtime</p>
              <p className="mt-1 text-slate-300">
                {hardware.selected.name ?? hardware.selected.device}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                PyTorch: {hardware.pytorch_available ? 'available' : 'unavailable'}
              </p>
            </div>
            <Link to="/datasets" className={secondaryButtonClass}>
              Manage datasets
            </Link>
          </div>
        </Card>
      </div>

      <Card className="mt-6">
        <CardHeader
          title="Dataset inventory"
          description="Immutable imports registered in the local DataHub"
        />
        <div className="p-5">
          {datasets.length === 0 ? (
            <EmptyState
              title="No datasets imported"
              description="Use Dataset Manager to upload a CSV, JSON, JSONL, TXT, or image folder."
              action={
                <Link to="/datasets" className={secondaryButtonClass}>
                  Open Dataset Manager
                </Link>
              }
            />
          ) : (
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {datasets.slice(0, 6).map((dataset) => (
                <Link
                  key={dataset.dataset_id}
                  to={`/datasets?selected=${dataset.dataset_id}`}
                  className="rounded-lg border border-slate-800 p-4 transition hover:border-cyan-700"
                >
                  <p className="font-medium text-slate-200">{dataset.name}</p>
                  <p className="mt-2 text-xs text-slate-500">
                    {dataset.format} | {dataset.record_count} records | {dataset.file_count} file(s)
                  </p>
                </Link>
              ))}
            </div>
          )}
        </div>
      </Card>
    </div>
  );
}
