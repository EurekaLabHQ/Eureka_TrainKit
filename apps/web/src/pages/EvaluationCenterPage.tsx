import { useCallback, useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, errorMessage } from '../api/client';
import { useResource } from '../hooks/useResource';
import { formatDate, formatValue } from '../format';
import type { EvaluationResponse } from '../types';
import {
  Card,
  CardHeader,
  EmptyState,
  ErrorState,
  LoadingState,
  MetricCard,
  PageHeader,
  StatusBadge,
  buttonClass,
  inputClass,
} from '../components/ui';

const metricOptions = ['accuracy', 'precision', 'recall', 'f1'];

export default function EvaluationCenterPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [selectedId, setSelectedId] = useState(searchParams.get('selected') ?? '');
  const [metrics, setMetrics] = useState<string[]>(['accuracy', 'f1']);
  const [result, setResult] = useState<EvaluationResponse | null>(null);
  const [evaluating, setEvaluating] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const listLoader = useCallback(() => api.listExperiments(), []);
  const list = useResource(listLoader);
  const selectedLoader = useCallback(
    () =>
      selectedId
        ? Promise.all([api.getExperiment(selectedId), api.evaluationHistory(selectedId)])
        : Promise.resolve(null),
    [selectedId]
  );
  const selected = useResource(selectedLoader);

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
    setResult(null);
    setActionError(null);
  }

  async function runEvaluation() {
    if (!selectedId || metrics.length === 0) return;
    setEvaluating(true);
    setActionError(null);
    try {
      setResult(await api.evaluate(selectedId, metrics));
      selected.reload();
    } catch (reason) {
      setActionError(errorMessage(reason));
    } finally {
      setEvaluating(false);
    }
  }

  if (list.loading) return <LoadingState label="Loading evaluation center..." />;
  if (list.error) return <ErrorState message={list.error} onRetry={list.reload} />;

  const experiment = selected.data?.[0] ?? null;
  const history = selected.data?.[1] ?? null;
  const details = result?.evaluation.details ?? {};
  const confusionMatrix = details.confusion_matrix as number[][] | undefined;
  const labels = (details.labels as string[] | undefined) ?? [];
  const perClass = details.per_class as Record<string, Record<string, number>> | undefined;
  const chartData = perClass
    ? Object.entries(perClass).map(([label, values]) => ({
        label,
        precision: values.precision,
        recall: values.recall,
        f1: values.f1,
      }))
    : [];

  return (
    <div>
      <PageHeader
        title="Evaluation Center"
        description="Run EvalLab against persisted checkpoints and inspect real classification metrics and metric history."
      />
      <div className="grid gap-6 xl:grid-cols-3">
        <Card>
          <CardHeader title="Experiment" description="Select a persisted training experiment" />
          <div className="space-y-4 p-5">
            <select
              value={selectedId}
              onChange={(event) => select(event.target.value)}
              className={inputClass}
            >
              <option value="">Select an experiment</option>
              {list.data?.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} ({item.status})
                </option>
              ))}
            </select>
            {experiment && (
              <div className="rounded-lg bg-slate-950/40 p-3 text-sm">
                <div className="flex items-center justify-between gap-2">
                  <p className="font-medium text-slate-200">{experiment.name}</p>
                  <StatusBadge status={experiment.status} />
                </div>
                <p className="mt-2 font-mono text-xs text-slate-600">{experiment.id}</p>
              </div>
            )}
            <div>
              <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Metrics to compute
              </p>
              <div className="flex flex-wrap gap-3">
                {metricOptions.map((metric) => (
                  <label key={metric} className="flex items-center gap-2 text-xs text-slate-300">
                    <input
                      type="checkbox"
                      checked={metrics.includes(metric)}
                      onChange={() =>
                        setMetrics((current) =>
                          current.includes(metric)
                            ? current.filter((item) => item !== metric)
                            : [...current, metric]
                        )
                      }
                    />
                    {metric}
                  </label>
                ))}
              </div>
            </div>
            <button
              type="button"
              onClick={runEvaluation}
              disabled={!selectedId || evaluating || metrics.length === 0}
              className={buttonClass}
            >
              {evaluating ? 'Evaluating...' : 'Run evaluation'}
            </button>
            {actionError && <ErrorState message={actionError} />}
          </div>
        </Card>

        <Card className="xl:col-span-2">
          <CardHeader title="Persisted metrics" description="Latest values stored in SQLite" />
          <div className="p-5">
            {!selectedId ? (
              <EmptyState
                title="Select an experiment"
                description="Evaluation results will appear here after you choose a real experiment."
              />
            ) : selected.loading ? (
              <LoadingState label="Loading evaluation history..." />
            ) : selected.error ? (
              <ErrorState message={selected.error} onRetry={selected.reload} />
            ) : history && Object.keys(history.metrics).length ? (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {Object.entries(history.metrics).map(([name, value]) => (
                  <MetricCard key={name} label={name} value={value} />
                ))}
              </div>
            ) : (
              <EmptyState
                title="No persisted metrics"
                description="Complete a training run or run evaluation to record metrics."
              />
            )}
          </div>
        </Card>
      </div>

      {result && (
        <div className="mt-6 space-y-6">
          <Card>
            <CardHeader title="Latest evaluation" description={`Run ${result.run_id}`} />
            <div className="p-5">
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {Object.entries(result.metrics).map(([name, value]) => (
                  <MetricCard key={name} label={name} value={value} />
                ))}
              </div>
            </div>
          </Card>
          <div className="grid gap-6 xl:grid-cols-2">
            <Card>
              <CardHeader
                title="Confusion matrix"
                description="Rows are actual labels; columns are predicted labels"
              />
              <div className="overflow-x-auto p-5">
                {confusionMatrix ? (
                  <table className="w-full text-left text-sm">
                    <thead className="text-xs text-slate-500">
                      <tr>
                        <th className="pb-3">Actual / predicted</th>
                        {labels.map((label) => (
                          <th key={label} className="pb-3">
                            {label}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800">
                      {confusionMatrix.map((row, rowIndex) => (
                        <tr key={rowIndex}>
                          <td className="py-3 font-medium text-slate-300">
                            {labels[rowIndex] ?? rowIndex}
                          </td>
                          {row.map((value, columnIndex) => (
                            <td key={columnIndex} className="py-3 text-slate-400">
                              {value}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : (
                  <EmptyState
                    title="No confusion matrix"
                    description="The selected metrics did not include matrix details."
                  />
                )}
              </div>
            </Card>
            <Card>
              <CardHeader
                title="Per-class performance"
                description="Precision, recall, and F1 by label"
              />
              <div className="h-72 p-5">
                {chartData.length ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData}>
                      <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                      <XAxis dataKey="label" stroke="#64748b" />
                      <YAxis stroke="#64748b" />
                      <Tooltip
                        contentStyle={{ background: '#0f172a', border: '1px solid #334155' }}
                      />
                      <Bar dataKey="precision" fill="#22d3ee" />
                      <Bar dataKey="recall" fill="#a78bfa" />
                      <Bar dataKey="f1" fill="#34d399" />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <EmptyState
                    title="No per-class metrics"
                    description="Run evaluation with classification metrics to populate this chart."
                  />
                )}
              </div>
            </Card>
          </div>
        </div>
      )}

      <Card className="mt-6">
        <CardHeader title="Metric history" description="Values persisted for this experiment" />
        <div className="p-5">
          {history?.metric_history.length ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="text-xs uppercase tracking-wide text-slate-500">
                  <tr>
                    <th className="pb-3">Metric</th>
                    <th className="pb-3">Value</th>
                    <th className="pb-3">Recorded</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {history.metric_history
                    .slice(-20)
                    .reverse()
                    .map((entry, index) => (
                      <tr key={`${entry.name}-${index}`}>
                        <td className="py-3 text-slate-300">{entry.name}</td>
                        <td className="py-3 font-mono text-xs text-cyan-300">
                          {formatValue(entry.value)}
                        </td>
                        <td className="py-3 text-slate-500">{formatDate(entry.created_at)}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          ) : (
            <EmptyState
              title="No metric history"
              description="Metric records are created by real training and evaluation runs."
            />
          )}
        </div>
      </Card>
    </div>
  );
}
