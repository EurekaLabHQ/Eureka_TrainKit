import { useCallback, useState } from 'react';
import { Link } from 'react-router-dom';
import { api, errorMessage } from '../api/client';
import { useResource } from '../hooks/useResource';
import { formatDate } from '../format';
import type { RegistryEntry } from '../types';
import {
  Card,
  CardHeader,
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
  StatusBadge,
  buttonClass,
  secondaryButtonClass,
} from '../components/ui';

function entryKey(entry: RegistryEntry): string {
  return `${entry.experiment_id}:${entry.checkpoint}`;
}

export default function ModelRegistryPage() {
  const loader = useCallback(() => api.registry(), []);
  const resource = useResource(loader);
  const [selected, setSelected] = useState<RegistryEntry | null>(null);
  const [exporting, setExporting] = useState(false);
  const [output, setOutput] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  async function exportCheckpoint() {
    if (!selected) return;
    setExporting(true);
    setActionError(null);
    setOutput(null);
    try {
      const result = await api.exportModel(selected.experiment_id, selected.checkpoint);
      setOutput(result.output);
    } catch (reason) {
      setActionError(errorMessage(reason));
    } finally {
      setExporting(false);
    }
  }

  return (
    <div>
      <PageHeader
        title="Model Registry"
        description="Browse checkpoints persisted from real experiments and export them into the workspace exports directory."
      />
      <Card>
        <CardHeader
          title="Checkpoint artifacts"
          description="Metadata comes from experiment checkpoint associations"
          action={
            selected ? (
              <button
                type="button"
                onClick={exportCheckpoint}
                disabled={exporting}
                className={buttonClass}
              >
                {exporting ? 'Exporting...' : 'Export selected'}
              </button>
            ) : undefined
          }
        />
        <div className="p-5">
          {actionError && (
            <div className="mb-4">
              <ErrorState message={actionError} />
            </div>
          )}
          {output && (
            <div className="mb-4 rounded-lg border border-emerald-800 bg-emerald-950/20 p-3 text-sm text-emerald-300">
              Exported to <span className="break-all font-mono">{output}</span>
            </div>
          )}
          {resource.loading ? (
            <LoadingState label="Loading model registry..." />
          ) : resource.error ? (
            <ErrorState message={resource.error} onRetry={resource.reload} />
          ) : resource.data?.length ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="text-xs uppercase tracking-wide text-slate-500">
                  <tr>
                    <th className="pb-3">Experiment</th>
                    <th className="pb-3">Model</th>
                    <th className="pb-3">Checkpoint</th>
                    <th className="pb-3">Epoch / step</th>
                    <th className="pb-3">Created</th>
                    <th className="pb-3" />
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {resource.data.map((entry) => (
                    <tr
                      key={entryKey(entry)}
                      className={
                        selected && entryKey(selected) === entryKey(entry) ? 'bg-cyan-950/20' : ''
                      }
                    >
                      <td className="py-3">
                        <Link
                          to={`/experiments?selected=${entry.experiment_id}`}
                          className="font-medium text-slate-200 hover:text-cyan-300"
                        >
                          {entry.experiment_name}
                        </Link>
                        <div className="mt-1">
                          <StatusBadge status={entry.experiment_status} />
                        </div>
                      </td>
                      <td className="py-3 text-slate-400">
                        {entry.model ?? 'unknown'}
                        <p className="mt-1 text-xs text-slate-600">
                          {entry.framework ?? 'framework unknown'}
                        </p>
                      </td>
                      <td className="py-3 font-mono text-xs text-slate-300">{entry.checkpoint}</td>
                      <td className="py-3 text-slate-400">
                        {entry.epoch ?? '-'} / {entry.step ?? '-'}
                      </td>
                      <td className="py-3 text-slate-500">{formatDate(entry.created_at)}</td>
                      <td className="py-3 text-right">
                        <button
                          type="button"
                          onClick={() => {
                            setSelected(entry);
                            setOutput(null);
                            setActionError(null);
                          }}
                          className="text-xs text-cyan-400 hover:text-cyan-300"
                        >
                          Select
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <EmptyState
              title="No registered models"
              description="Complete a training run to create checkpoint artifacts. The registry does not contain demonstration entries."
              action={
                <Link to="/pipeline" className={secondaryButtonClass}>
                  Launch training
                </Link>
              }
            />
          )}
        </div>
      </Card>
      {selected && (
        <Card className="mt-6">
          <CardHeader
            title="Selected checkpoint"
            description="Artifact association and export destination"
          />
          <div className="space-y-3 p-5 text-sm">
            <p className="break-all font-mono text-xs text-slate-300">{selected.path}</p>
            <p className="text-slate-400">
              Experiment{' '}
              <Link
                className="text-cyan-400"
                to={`/experiments?selected=${selected.experiment_id}`}
              >
                {selected.experiment_id}
              </Link>
            </p>
            <p className="text-slate-500">
              Use Export selected to copy the checkpoint into this workspace's exports directory.
            </p>
          </div>
        </Card>
      )}
    </div>
  );
}
