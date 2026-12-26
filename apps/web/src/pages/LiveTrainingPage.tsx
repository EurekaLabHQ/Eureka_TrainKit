import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, errorMessage, trainingSocketUrl } from '../api/client';
import { useResource } from '../hooks/useResource';
import { formatDate, formatValue } from '../format';
import type { TrainingEvent, TrainingJob } from '../types';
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

interface SocketMessage {
  type: string;
  job?: TrainingJob;
  event?: TrainingEvent;
}

export default function LiveTrainingPage() {
  const [searchParams] = useSearchParams();
  const jobId = searchParams.get('job') ?? '';
  const [job, setJob] = useState<TrainingJob | null>(null);
  const [events, setEvents] = useState<TrainingEvent[]>([]);
  const [socketError, setSocketError] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);
  const jobsLoader = useCallback(() => api.listTrainingRuns(), []);
  const jobs = useResource(jobsLoader);

  useEffect(() => {
    if (!jobId) {
      setJob(null);
      setEvents([]);
      return;
    }
    let active = true;
    let socket: WebSocket | null = null;
    setJob(null);
    setEvents([]);
    setSocketError(null);

    const applyJob = (incoming: TrainingJob) => {
      if (!active) return;
      setJob((current) => {
        if (
          current &&
          ['completed', 'failed'].includes(current.status) &&
          !['completed', 'failed'].includes(incoming.status)
        )
          return current;
        return incoming;
      });
    };
    api
      .getTrainingRun(jobId)
      .then(applyJob)
      .catch((reason: unknown) => {
        if (active) setSocketError(errorMessage(reason));
      });

    socket = new WebSocket(trainingSocketUrl(jobId));
    socket.onopen = () => {
      if (active) {
        setConnected(true);
        setSocketError(null);
      }
    };
    socket.onmessage = (message) => {
      if (!active) return;
      try {
        const payload = JSON.parse(String(message.data)) as SocketMessage;
        if (payload.type === 'job_snapshot' && payload.job) applyJob(payload.job);
        if (payload.type !== 'job_event' || !payload.event) return;
        const event = payload.event;
        setEvents((current) =>
          current.some((item) => JSON.stringify(item) === JSON.stringify(event))
            ? current
            : [...current, event]
        );
        setJob((current) => {
          if (!current) return current;
          if (event.event_type === 'job_started') return { ...current, status: 'running' };
          if (event.event_type === 'run_started')
            return {
              ...current,
              experiment_id: event.experiment_id ?? current.experiment_id,
              run_id: event.run_id ?? current.run_id,
            };
          if (event.event_type === 'job_completed')
            return {
              ...current,
              status: 'completed',
              experiment_id: event.experiment_id ?? current.experiment_id,
              run_id: event.run_id ?? current.run_id,
              metrics: event.metrics ?? current.metrics,
            };
          if (event.event_type === 'job_failed')
            return { ...current, status: 'failed', error: event.error ?? current.error };
          return current;
        });
      } catch {
        if (active) setSocketError('Received an invalid WebSocket event.');
      }
    };
    socket.onerror = () => {
      if (active) setSocketError('WebSocket unavailable; using polling updates.');
    };
    socket.onclose = () => {
      if (active) setConnected(false);
    };

    const interval = window.setInterval(() => {
      api
        .getTrainingRun(jobId)
        .then(applyJob)
        .catch((reason: unknown) => {
          if (active) setSocketError(errorMessage(reason));
        });
    }, 2000);
    return () => {
      active = false;
      window.clearInterval(interval);
      socket?.close();
    };
  }, [jobId]);

  const chartData = useMemo(
    () =>
      events
        .filter((event) => event.event_type === 'epoch_end')
        .map((event) => ({
          epoch: event.epoch ?? 0,
          loss: event.metrics?.loss,
          accuracy: event.metrics?.accuracy,
          val_loss: event.metrics?.val_loss,
          val_accuracy: event.metrics?.val_accuracy,
        })),
    [events]
  );

  if (!jobId) {
    return (
      <div>
        <PageHeader
          title="Live Training Monitor"
          description="Select a real background job to inspect its status, metrics, and event stream."
          actions={
            <Link to="/pipeline" className={secondaryButtonClass}>
              Launch a job
            </Link>
          }
        />
        <Card>
          <CardHeader
            title="Training jobs in this API process"
            description="Completed experiments remain available in Experiment History after a restart"
          />
          <div className="p-5">
            {jobs.loading ? (
              <LoadingState label="Loading training jobs..." />
            ) : jobs.error ? (
              <ErrorState message={jobs.error} onRetry={jobs.reload} />
            ) : jobs.data?.length ? (
              <div className="space-y-2">
                {jobs.data.map((item) => (
                  <Link
                    key={item.job_id}
                    to={`/training?job=${item.job_id}`}
                    className="flex flex-col gap-2 rounded-lg border border-slate-800 p-4 transition hover:border-cyan-700 sm:flex-row sm:items-center sm:justify-between"
                  >
                    <div>
                      <p className="font-medium text-slate-200">{item.name}</p>
                      <p className="mt-1 text-xs text-slate-500">
                        {item.model} | {item.dataset} | {formatDate(item.created_at)}
                      </p>
                    </div>
                    <StatusBadge status={item.status} />
                  </Link>
                ))}
              </div>
            ) : (
              <EmptyState
                title="No training jobs in this process"
                description="Launch a job from Pipeline Configuration. Persisted experiments are still available in Experiment History."
                action={
                  <Link to="/pipeline" className={secondaryButtonClass}>
                    Open Pipeline Configuration
                  </Link>
                }
              />
            )}
          </div>
        </Card>
      </div>
    );
  }

  return (
    <div>
      <PageHeader
        title="Live Training Monitor"
        description={job ? `${job.name} | ${job.model} | ${job.dataset}` : `Job ${jobId}`}
        actions={
          job?.experiment_id ? (
            <Link
              to={`/experiments?selected=${job.experiment_id}`}
              className={secondaryButtonClass}
            >
              Open experiment
            </Link>
          ) : (
            <Link to="/pipeline" className={secondaryButtonClass}>
              New run
            </Link>
          )
        }
      />
      <div className="mb-4 flex flex-wrap items-center gap-3 text-xs text-slate-500">
        <span className={`h-2 w-2 rounded-full ${connected ? 'bg-emerald-400' : 'bg-amber-400'}`} />
        {connected ? 'WebSocket connected' : 'Polling fallback'}
        {socketError && <span className="text-amber-300">{socketError}</span>}
        <span className="font-mono">{jobId}</span>
      </div>
      {!job ? (
        socketError ? (
          <ErrorState message={socketError} />
        ) : (
          <LoadingState label="Connecting to training job..." />
        )
      ) : (
        <>
          <Card>
            <div className="flex flex-col gap-4 p-5 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <div className="flex items-center gap-3">
                  <h2 className="text-lg font-semibold text-slate-100">{job.name}</h2>
                  <StatusBadge status={job.status} />
                </div>
                <p className="mt-2 text-sm text-slate-400">
                  {job.model} on {job.dataset}
                </p>
                <p className="mt-1 font-mono text-xs text-slate-600">
                  Experiment: {job.experiment_id ?? 'assigned when the run starts'} | Run:{' '}
                  {job.run_id ?? 'pending'}
                </p>
              </div>
              <div className="text-xs text-slate-500">
                <p>Started: {formatDate(job.started_at)}</p>
                <p className="mt-1">Finished: {formatDate(job.finished_at)}</p>
              </div>
            </div>
            {job.error && (
              <div className="border-t border-red-900 p-5">
                <ErrorState message={`${job.error.code}: ${job.error.message}`} />
              </div>
            )}
          </Card>

          <div className="mt-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {Object.entries(job.metrics).length ? (
              Object.entries(job.metrics).map(([name, value]) => (
                <MetricCard key={name} label={name} value={value} />
              ))
            ) : (
              <div className="sm:col-span-2 xl:col-span-4">
                <EmptyState
                  title="No metrics yet"
                  description="Epoch and evaluation metrics will appear here as the real job reports them."
                />
              </div>
            )}
          </div>

          <div className="mt-6 grid gap-6 xl:grid-cols-3">
            <Card className="xl:col-span-2">
              <CardHeader title="Epoch metrics" description="Derived from epoch_end events" />
              <div className="h-80 p-5">
                {chartData.length ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData}>
                      <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                      <XAxis dataKey="epoch" stroke="#64748b" />
                      <YAxis stroke="#64748b" />
                      <Tooltip
                        contentStyle={{
                          background: '#0f172a',
                          border: '1px solid #334155',
                          borderRadius: 8,
                        }}
                      />
                      <Legend />
                      <Line type="monotone" dataKey="loss" stroke="#22d3ee" dot={false} />
                      <Line type="monotone" dataKey="val_loss" stroke="#a78bfa" dot={false} />
                      <Line type="monotone" dataKey="accuracy" stroke="#34d399" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <EmptyState
                    title="Waiting for epoch events"
                    description="The chart is populated only after training emits real epoch metrics."
                  />
                )}
              </div>
            </Card>
            <Card>
              <CardHeader title="Event stream" description="Latest events first" />
              <div className="max-h-96 overflow-y-auto p-5">
                {events.length === 0 ? (
                  <EmptyState
                    title="No events received"
                    description="Connect to the job stream or wait for the next training event."
                  />
                ) : (
                  <div className="space-y-3">
                    {[...events]
                      .reverse()
                      .slice(0, 30)
                      .map((event, index) => (
                        <div
                          key={`${event.timestamp ?? 'event'}-${index}`}
                          className="rounded-lg border border-slate-800 p-3 text-xs"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-medium text-cyan-300">{event.event_type}</span>
                            <span className="text-slate-500">
                              epoch {event.epoch ?? '-'} / step {event.step ?? '-'}
                            </span>
                          </div>
                          {event.metrics && (
                            <p className="mt-2 break-words font-mono text-slate-400">
                              {formatValue(event.metrics)}
                            </p>
                          )}
                          {event.error && (
                            <p className="mt-2 text-red-300">{event.error.message}</p>
                          )}
                        </div>
                      ))}
                  </div>
                )}
              </div>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
