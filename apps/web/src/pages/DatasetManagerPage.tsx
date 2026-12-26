import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { useSearchParams } from 'react-router-dom';
import { api, errorMessage } from '../api/client';
import { useResource } from '../hooks/useResource';
import { formatBytes } from '../format';
import type { DatasetBuildResult } from '../types';
import {
  Card,
  CardHeader,
  EmptyState,
  ErrorState,
  Field,
  LoadingState,
  PageHeader,
  buttonClass,
  inputClass,
  secondaryButtonClass,
} from '../components/ui';

type ValidationResult = Awaited<ReturnType<typeof api.validateDataset>>;

export default function DatasetManagerPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [selectedId, setSelectedId] = useState(searchParams.get('selected') ?? '');
  const [file, setFile] = useState<File | null>(null);
  const [uploadName, setUploadName] = useState('');
  const [path, setPath] = useState('');
  const [pathName, setPathName] = useState('');
  const [formError, setFormError] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);
  const [validation, setValidation] = useState<ValidationResult | null>(null);
  const [validating, setValidating] = useState(false);
  const [build, setBuild] = useState<DatasetBuildResult | null>(null);
  const [building, setBuilding] = useState(false);
  const [ratios, setRatios] = useState({ train: 0.7, validation: 0.15, test: 0.15 });

  const listLoader = useCallback(() => api.listDatasets(), []);
  const list = useResource(listLoader);
  const detailsLoader = useCallback(
    () => (selectedId ? api.getDataset(selectedId) : Promise.resolve(null)),
    [selectedId]
  );
  const details = useResource(detailsLoader);

  useEffect(() => {
    const requested = searchParams.get('selected');
    if (requested) setSelectedId(requested);
  }, [searchParams]);

  useEffect(() => {
    if (!selectedId && list.data?.length) setSelectedId(list.data[0].dataset_id);
  }, [list.data, selectedId]);

  function selectDataset(id: string) {
    setSelectedId(id);
    setSearchParams({ selected: id });
    setValidation(null);
    setBuild(null);
  }

  async function importUpload(event: FormEvent) {
    event.preventDefault();
    setFormError(null);
    if (!file) {
      setFormError('Choose a file to upload.');
      return;
    }
    setImporting(true);
    try {
      const result = await api.importDatasetUpload(file, uploadName || undefined);
      selectDataset(result.dataset.dataset_id);
      list.reload();
      setFile(null);
      setUploadName('');
    } catch (reason) {
      setFormError(errorMessage(reason));
    } finally {
      setImporting(false);
    }
  }

  async function importPath(event: FormEvent) {
    event.preventDefault();
    setFormError(null);
    if (!path.trim()) {
      setFormError('Enter a server-local dataset path.');
      return;
    }
    setImporting(true);
    try {
      const result = await api.importDatasetPath(path, pathName || undefined);
      selectDataset(result.dataset.dataset_id);
      list.reload();
      setPath('');
      setPathName('');
    } catch (reason) {
      setFormError(errorMessage(reason));
    } finally {
      setImporting(false);
    }
  }

  async function validateSelected() {
    if (!selectedId) return;
    setValidating(true);
    setFormError(null);
    try {
      setValidation(await api.validateDataset(selectedId));
    } catch (reason) {
      setFormError(errorMessage(reason));
    } finally {
      setValidating(false);
    }
  }

  async function buildSelected() {
    if (!selectedId) return;
    setBuilding(true);
    setFormError(null);
    try {
      setBuild(await api.buildDataset({ dataset_id: selectedId, ratios, random_state: 42 }));
    } catch (reason) {
      setFormError(errorMessage(reason));
    } finally {
      setBuilding(false);
    }
  }

  const currentDetails = details.data;

  return (
    <div>
      <PageHeader
        title="Dataset Manager"
        description="Import immutable datasets, inspect their structure, validate them read-only, and build reproducible splits."
      />

      <div className="grid gap-6 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader
            title="Imported datasets"
            description="Original files are preserved by DataHub"
          />
          <div className="p-5">
            {list.loading ? (
              <LoadingState label="Loading datasets..." />
            ) : list.error ? (
              <ErrorState message={list.error} onRetry={list.reload} />
            ) : list.data?.length ? (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="text-xs uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="pb-3">Name</th>
                      <th className="pb-3">Format</th>
                      <th className="pb-3">Records</th>
                      <th className="pb-3">Size</th>
                      <th className="pb-3" />
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {list.data.map((dataset) => (
                      <tr
                        key={dataset.dataset_id}
                        className={dataset.dataset_id === selectedId ? 'bg-cyan-950/20' : ''}
                      >
                        <td className="py-3">
                          <p className="font-medium text-slate-200">{dataset.name}</p>
                          <p className="mt-1 font-mono text-xs text-slate-600">
                            {dataset.dataset_id.slice(0, 8)}
                          </p>
                        </td>
                        <td className="py-3 text-slate-400">{dataset.format}</td>
                        <td className="py-3 text-slate-400">{dataset.record_count}</td>
                        <td className="py-3 text-slate-400">{formatBytes(dataset.size_bytes)}</td>
                        <td className="py-3 text-right">
                          <button
                            type="button"
                            onClick={() => selectDataset(dataset.dataset_id)}
                            className="text-xs text-cyan-400 hover:text-cyan-300"
                          >
                            Inspect
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <EmptyState
                title="No datasets imported"
                description="Upload a file or import a server-local path to begin."
              />
            )}
          </div>
        </Card>

        <Card>
          <CardHeader title="Import data" description="uploads stay inside the workspace" />
          <div className="space-y-5 p-5">
            <form onSubmit={importUpload} className="space-y-3">
              <Field label="Upload a dataset file">
                <input
                  type="file"
                  className={inputClass}
                  onChange={(event) => setFile(event.target.files?.[0] ?? null)}
                />
              </Field>
              <Field label="Display name (optional)">
                <input
                  value={uploadName}
                  onChange={(event) => setUploadName(event.target.value)}
                  className={inputClass}
                  placeholder="My dataset"
                />
              </Field>
              <button type="submit" disabled={importing} className={buttonClass}>
                {importing ? 'Importing...' : 'Upload and import'}
              </button>
            </form>
            <div className="border-t border-slate-800 pt-4">
              <form onSubmit={importPath} className="space-y-3">
                <Field
                  label="Server-local path"
                  hint="Relative paths are resolved inside the API workspace."
                >
                  <input
                    value={path}
                    onChange={(event) => setPath(event.target.value)}
                    className={inputClass}
                    placeholder="./dataset.csv"
                  />
                </Field>
                <Field label="Display name (optional)">
                  <input
                    value={pathName}
                    onChange={(event) => setPathName(event.target.value)}
                    className={inputClass}
                  />
                </Field>
                <button type="submit" disabled={importing} className={secondaryButtonClass}>
                  {importing ? 'Importing...' : 'Import path'}
                </button>
              </form>
            </div>
            {formError && <ErrorState message={formError} />}
          </div>
        </Card>
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader
            title="Dataset inspection"
            description={selectedId ? `Selected ${selectedId}` : 'Select a dataset'}
            action={
              selectedId ? (
                <button
                  type="button"
                  onClick={validateSelected}
                  disabled={validating}
                  className={secondaryButtonClass}
                >
                  {validating ? 'Validating...' : 'Validate read-only'}
                </button>
              ) : undefined
            }
          />
          <div className="p-5">
            {!selectedId ? (
              <EmptyState
                title="Select a dataset"
                description="Choose an imported dataset to inspect its fields and preview."
              />
            ) : details.loading ? (
              <LoadingState label="Inspecting dataset..." />
            ) : details.error ? (
              <ErrorState message={details.error} onRetry={details.reload} />
            ) : currentDetails ? (
              <div className="space-y-5">
                <div className="grid gap-3 sm:grid-cols-3">
                  <div className="rounded-lg bg-slate-950/40 p-3 text-sm">
                    <span className="text-slate-500">Format</span>
                    <p className="mt-1 text-slate-200">{currentDetails.dataset.format}</p>
                  </div>
                  <div className="rounded-lg bg-slate-950/40 p-3 text-sm">
                    <span className="text-slate-500">Records</span>
                    <p className="mt-1 text-slate-200">{currentDetails.dataset.record_count}</p>
                  </div>
                  <div className="rounded-lg bg-slate-950/40 p-3 text-sm">
                    <span className="text-slate-500">Versions</span>
                    <p className="mt-1 text-slate-200">{currentDetails.dataset.versions.length}</p>
                  </div>
                </div>
                <div>
                  <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Fields
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {currentDetails.inspection.fields.map((field) => (
                      <span
                        key={field}
                        className="rounded-md border border-slate-700 px-2 py-1 font-mono text-xs text-slate-300"
                      >
                        {field}: {currentDetails.inspection.field_types[field] ?? 'unknown'}
                      </span>
                    ))}
                  </div>
                </div>
                {currentDetails.inspection.preview.length > 0 && (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="text-slate-500">
                        <tr>
                          {currentDetails.inspection.fields.map((field) => (
                            <th key={field} className="pb-2 pr-4">
                              {field}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800">
                        {currentDetails.inspection.preview.map((record, index) => (
                          <tr key={index}>
                            {currentDetails.inspection.fields.map((field) => (
                              <td key={field} className="py-2 pr-4 text-slate-300">
                                {String(record[field] ?? '')}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {validation && (
                  <div
                    className={`rounded-lg border p-3 text-sm ${validation.valid ? 'border-emerald-800 bg-emerald-950/20 text-emerald-300' : 'border-red-800 bg-red-950/20 text-red-300'}`}
                  >
                    <p className="font-medium">
                      {validation.valid ? 'Validation passed' : 'Validation found issues'}
                    </p>
                    {validation.errors.map((issue, index) => (
                      <p key={index} className="mt-1 text-xs">
                        {issue.message}
                      </p>
                    ))}
                  </div>
                )}
              </div>
            ) : null}
          </div>
        </Card>

        <Card>
          <CardHeader title="Build splits" description="Creates a new dataset version" />
          <div className="space-y-4 p-5">
            <div className="grid grid-cols-3 gap-2">
              {(['train', 'validation', 'test'] as const).map((name) => (
                <Field key={name} label={name}>
                  <input
                    type="number"
                    min="0"
                    max="1"
                    step="0.05"
                    value={ratios[name]}
                    onChange={(event) =>
                      setRatios((current) => ({ ...current, [name]: Number(event.target.value) }))
                    }
                    className={inputClass}
                  />
                </Field>
              ))}
            </div>
            <button
              type="button"
              onClick={buildSelected}
              disabled={!selectedId || building}
              className={buttonClass}
            >
              {building ? 'Building...' : 'Build dataset version'}
            </button>
            {build && (
              <div className="rounded-lg border border-slate-700 p-3 text-sm">
                <p className="font-mono text-xs text-cyan-300">{build.version.version_id}</p>
                <div className="mt-3 grid grid-cols-3 gap-2 text-center text-xs text-slate-300">
                  <span>
                    Train
                    <br />
                    <strong>{build.train.length}</strong>
                  </span>
                  <span>
                    Validation
                    <br />
                    <strong>{build.validation.length}</strong>
                  </span>
                  <span>
                    Test
                    <br />
                    <strong>{build.test.length}</strong>
                  </span>
                </div>
                <p className="mt-3 text-xs text-slate-500">
                  Integrity: {build.integrity.valid ? 'valid' : 'invalid'} | Leakage:{' '}
                  {build.leakage.valid ? 'clear' : 'issues'}
                </p>
              </div>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}
