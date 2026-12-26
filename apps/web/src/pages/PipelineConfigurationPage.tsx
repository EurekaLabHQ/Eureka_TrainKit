import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { api, errorMessage } from '../api/client';
import { useResource } from '../hooks/useResource';
import type { DatasetBuildResult, TrainingRunRequest } from '../types';
import {
  Card,
  CardHeader,
  ErrorState,
  Field,
  LoadingState,
  PageHeader,
  buttonClass,
  inputClass,
  secondaryButtonClass,
} from '../components/ui';

const metricOptions = ['accuracy', 'precision', 'recall', 'f1'];

export default function PipelineConfigurationPage() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const loader = useCallback(async () => {
    const [datasets, models, hardware] = await Promise.all([
      api.listDatasets(),
      api.listModels(),
      api.hardware(),
    ]);
    return { datasets, models, hardware };
  }, []);
  const resource = useResource(loader);
  const [datasetId, setDatasetId] = useState('');
  const [targetColumn, setTargetColumn] = useState('');
  const [name, setName] = useState('trainkit-run');
  const [modelName, setModelName] = useState('');
  const [device, setDevice] = useState('auto');
  const [epochs, setEpochs] = useState(1);
  const [batchSize, setBatchSize] = useState(32);
  const [testSize, setTestSize] = useState(0.2);
  const [randomState, setRandomState] = useState(42);
  const [learningRate, setLearningRate] = useState('');
  const [metrics, setMetrics] = useState<string[]>(['accuracy', 'f1']);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [build, setBuild] = useState<DatasetBuildResult | null>(null);
  const [building, setBuilding] = useState(false);

  useEffect(() => {
    if (!resource.data) return;
    if (!datasetId && resource.data.datasets.length)
      setDatasetId(resource.data.datasets[0].dataset_id);
    if (!modelName && resource.data.models.length) {
      const requested = searchParams.get('model');
      setModelName(
        resource.data.models.some((model) => model.name === requested)
          ? requested!
          : resource.data.models[0].name
      );
    }
  }, [resource.data, datasetId, modelName, searchParams]);

  useEffect(() => {
    const dataset = resource.data?.datasets.find((item) => item.dataset_id === datasetId);
    if (!dataset || targetColumn) return;
    const conventional = dataset.fields.find((field) =>
      ['target', 'label', 'y', 'class'].includes(field)
    );
    setTargetColumn(conventional ?? '');
  }, [resource.data, datasetId, targetColumn]);

  if (resource.loading) return <LoadingState label="Loading pipeline configuration..." />;
  if (resource.error) return <ErrorState message={resource.error} onRetry={resource.reload} />;
  if (!resource.data) return null;

  const selectedModel = resource.data.models.find((model) => model.name === modelName);
  const selectedDataset = resource.data.datasets.find(
    (dataset) => dataset.dataset_id === datasetId
  );

  async function launch(event: FormEvent) {
    event.preventDefault();
    setFormError(null);
    if (!selectedDataset || !selectedModel || !targetColumn.trim()) {
      setFormError('Select a dataset and model, and provide a target column.');
      return;
    }
    setSubmitting(true);
    const training: Record<string, unknown> = {
      epochs,
      batch_size: batchSize,
      test_size: testSize,
      random_state: randomState,
    };
    if (learningRate) training.learning_rate = Number(learningRate);
    const payload: TrainingRunRequest = {
      name,
      dataset_id: datasetId,
      target_column: targetColumn,
      model: { name: selectedModel.name, framework: selectedModel.framework },
      training,
      evaluation: { metrics },
      hardware: { device },
    };
    try {
      const job = await api.startTraining(payload);
      navigate(`/training?job=${job.job_id}`);
    } catch (reason) {
      setFormError(errorMessage(reason));
    } finally {
      setSubmitting(false);
    }
  }

  async function prepareSplits() {
    if (!datasetId) return;
    setBuilding(true);
    setFormError(null);
    try {
      setBuild(
        await api.buildDataset({
          dataset_id: datasetId,
          ratios: { train: 1 - testSize, validation: 0, test: testSize },
          random_state: randomState,
          stratify_column: targetColumn || undefined,
        })
      );
    } catch (reason) {
      setFormError(errorMessage(reason));
    } finally {
      setBuilding(false);
    }
  }

  return (
    <div>
      <PageHeader
        title="Pipeline Configuration"
        description="Configure and launch a real local training job. The API persists the experiment and streams its actual status."
      />
      <form onSubmit={launch} className="grid gap-6 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader
            title="Run configuration"
            description="Values are validated by the shared core configuration models"
          />
          <div className="grid gap-4 p-5 sm:grid-cols-2">
            <Field label="Experiment name">
              <input
                required
                value={name}
                onChange={(event) => setName(event.target.value)}
                className={inputClass}
              />
            </Field>
            <Field label="Dataset">
              <select
                required
                value={datasetId}
                onChange={(event) => {
                  setDatasetId(event.target.value);
                  setTargetColumn('');
                  setBuild(null);
                }}
                className={inputClass}
              >
                <option value="">Select a dataset</option>
                {resource.data.datasets.map((dataset) => (
                  <option key={dataset.dataset_id} value={dataset.dataset_id}>
                    {dataset.name} ({dataset.record_count} records)
                  </option>
                ))}
              </select>
            </Field>
            <Field
              label="Target column"
              hint={
                selectedDataset
                  ? `Available fields: ${selectedDataset.fields.join(', ')}`
                  : 'Import a dataset first'
              }
            >
              <input
                required
                value={targetColumn}
                onChange={(event) => setTargetColumn(event.target.value)}
                className={inputClass}
                placeholder="target"
              />
            </Field>
            <Field label="Model">
              <select
                required
                value={modelName}
                onChange={(event) => setModelName(event.target.value)}
                className={inputClass}
              >
                {resource.data.models.map((model) => (
                  <option key={model.name} value={model.name}>
                    {model.name} ({model.framework})
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Device">
              <select
                value={device}
                onChange={(event) => setDevice(event.target.value)}
                className={inputClass}
              >
                <option value="auto">auto (tested fallback)</option>
                {Object.keys(resource.data.hardware.devices).map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Epochs">
              <input
                required
                type="number"
                min="1"
                value={epochs}
                onChange={(event) => setEpochs(Number(event.target.value))}
                className={inputClass}
              />
            </Field>
            <Field label="Batch size">
              <input
                required
                type="number"
                min="1"
                value={batchSize}
                onChange={(event) => setBatchSize(Number(event.target.value))}
                className={inputClass}
              />
            </Field>
            <Field label="Test size">
              <input
                required
                type="number"
                min="0.01"
                max="0.99"
                step="0.05"
                value={testSize}
                onChange={(event) => setTestSize(Number(event.target.value))}
                className={inputClass}
              />
            </Field>
            <Field label="Random state">
              <input
                required
                type="number"
                value={randomState}
                onChange={(event) => setRandomState(Number(event.target.value))}
                className={inputClass}
              />
            </Field>
            <Field label="Learning rate (optional)">
              <input
                type="number"
                min="0"
                step="0.001"
                value={learningRate}
                onChange={(event) => setLearningRate(event.target.value)}
                className={inputClass}
                placeholder="Backend default"
              />
            </Field>
            <Field label="Evaluation metrics">
              <div className="flex flex-wrap gap-3 rounded-md border border-slate-700 p-3">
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
            </Field>
          </div>
          <div className="flex flex-wrap gap-3 border-t border-slate-800 p-5">
            <button
              type="submit"
              disabled={submitting || metrics.length === 0}
              className={buttonClass}
            >
              {submitting ? 'Launching...' : 'Launch training'}
            </button>
            <button
              type="button"
              onClick={prepareSplits}
              disabled={building || !datasetId}
              className={secondaryButtonClass}
            >
              {building ? 'Building...' : 'Prepare dataset splits'}
            </button>
          </div>
          {formError && (
            <div className="px-5 pb-5">
              <ErrorState message={formError} />
            </div>
          )}
          {build && (
            <div className="mx-5 mb-5 rounded-lg border border-slate-700 p-4 text-sm text-slate-300">
              Dataset version{' '}
              <span className="font-mono text-cyan-300">{build.version.version_id}</span>:{' '}
              {build.train.length} train / {build.validation.length} validation /{' '}
              {build.test.length} test
            </div>
          )}
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader title="Selected dataset" description="Real DataHub metadata" />
            <div className="space-y-3 p-5 text-sm">
              {selectedDataset ? (
                <>
                  <p className="font-medium text-slate-200">{selectedDataset.name}</p>
                  <p className="text-slate-400">
                    {selectedDataset.format} | {selectedDataset.record_count} records
                  </p>
                  <p className="break-all font-mono text-xs text-slate-600">
                    {selectedDataset.dataset_id}
                  </p>
                </>
              ) : (
                <p className="text-slate-500">Select a dataset to see its metadata.</p>
              )}
            </div>
          </Card>
          <Card>
            <CardHeader title="Runtime capability" description="Detected by the hardware adapter" />
            <div className="space-y-2 p-5 text-sm">
              <p className="text-slate-300">
                {resource.data.hardware.selected.device}:{' '}
                {resource.data.hardware.selected.available ? 'available' : 'unavailable'}
              </p>
              <p className="text-xs text-slate-500">
                Backend: {resource.data.hardware.selected.backend}
              </p>
              <p className="text-xs text-slate-500">
                PyTorch:{' '}
                {resource.data.hardware.pytorch_available
                  ? resource.data.hardware.pytorch_version
                  : 'not installed'}
              </p>
            </div>
          </Card>
          <Card>
            <CardHeader title="Selected model" description="Shared training adapter" />
            <div className="p-5 text-sm">
              {selectedModel ? (
                <>
                  <p className="font-medium text-slate-200">{selectedModel.name}</p>
                  <p className="mt-2 text-slate-400">
                    {selectedModel.framework} | {selectedModel.task}
                  </p>
                  <p className="mt-2 text-xs text-slate-500">
                    Optional dependency extra: {selectedModel.extra}
                  </p>
                </>
              ) : (
                <p className="text-slate-500">Select a model.</p>
              )}
            </div>
          </Card>
        </div>
      </form>
    </div>
  );
}
