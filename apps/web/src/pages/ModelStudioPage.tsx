import { useCallback } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../api/client';
import { useResource } from '../hooks/useResource';
import {
  Card,
  CardHeader,
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
  StatusBadge,
  secondaryButtonClass,
} from '../components/ui';

export default function ModelStudioPage() {
  const loader = useCallback(async () => {
    const [models, hardware, registry] = await Promise.all([
      api.listModels(),
      api.hardware(),
      api.registry(),
    ]);
    return { models, hardware, registry };
  }, []);
  const resource = useResource(loader);

  if (resource.loading) return <LoadingState label="Loading model studio..." />;
  if (resource.error) return <ErrorState message={resource.error} onRetry={resource.reload} />;
  if (!resource.data) return null;
  const { models, hardware, registry } = resource.data;

  return (
    <div>
      <PageHeader
        title="Model Studio"
        description="Browse the actual training adapters and runtime devices available to this TrainKit installation."
        actions={
          <Link to="/registry" className={secondaryButtonClass}>
            Open model registry
          </Link>
        }
      />
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        {models.map((model) => (
          <Card key={model.name}>
            <CardHeader title={model.name} description={`${model.framework} adapter`} />
            <div className="space-y-4 p-5">
              <div className="text-sm text-slate-400">
                <p>{model.task}</p>
                <p className="mt-2 text-xs text-slate-500">Optional extra: {model.extra}</p>
              </div>
              <Link
                to={`/pipeline?model=${encodeURIComponent(model.name)}`}
                className={secondaryButtonClass}
              >
                Configure this model
              </Link>
            </div>
          </Card>
        ))}
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader
            title="Runtime devices"
            description="Availability is based on runtime API and tensor probes"
          />
          <div className="overflow-x-auto p-5">
            <table className="w-full text-left text-sm">
              <thead className="text-xs uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="pb-3">Device</th>
                  <th className="pb-3">Status</th>
                  <th className="pb-3">Backend</th>
                  <th className="pb-3">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {Object.values(hardware.devices).map((device) => (
                  <tr key={device.device}>
                    <td className="py-3 font-medium text-slate-200">{device.device}</td>
                    <td className="py-3">
                      <StatusBadge
                        status={device.available ? 'completed' : 'failed'}
                        label={device.available ? 'available' : 'unavailable'}
                      />
                    </td>
                    <td className="py-3 text-slate-400">{device.backend}</td>
                    <td className="py-3 text-xs text-slate-500">
                      {device.error ?? device.name ?? 'Runtime capability reported by TrainKit'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <Card>
          <CardHeader title="Registered checkpoints" description="Persisted experiment artifacts" />
          <div className="p-5">
            {registry.length === 0 ? (
              <EmptyState
                title="No checkpoints registered"
                description="Complete a training run to populate the model registry."
              />
            ) : (
              <>
                <p className="text-3xl font-semibold text-slate-100">{registry.length}</p>
                <p className="mt-2 text-sm text-slate-400">
                  checkpoint artifact(s) across{' '}
                  {new Set(registry.map((entry) => entry.experiment_id)).size} experiment(s)
                </p>
                <Link to="/registry" className={`${secondaryButtonClass} mt-5`}>
                  Inspect registry
                </Link>
              </>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}
