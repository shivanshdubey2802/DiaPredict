import { useState } from 'react';
import { Database, Play, Trash2, Upload } from 'lucide-react';
import { CorrelationHeatmap, InvalidZeroBarChart, OutcomeHistogramChart } from '../charts/ResearchCharts';
import { ErrorState, LoadingState, MetricCard, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';
import { formatFixed } from '../utils/format';

export function DatasetExplorerPage() {
  const [feature, setFeature] = useState<string | undefined>(undefined);
  const [outcome, setOutcome] = useState<'all' | '0' | '1'>('all');
  const [offset, setOffset] = useState(0);
  const [targetCol, setTargetCol] = useState('Outcome');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [actionBusy, setActionBusy] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionNotice, setActionNotice] = useState<string | null>(null);
  const limit = 15;

  const { data, loading, error, reload } = useAsync(
    (signal) => api.getDatasetExplorer({ feature, outcome, limit, offset }, signal),
    [feature, outcome, offset],
  );

  const handleUpload = async () => {
    if (!selectedFile || actionBusy !== null) return;
    setActionBusy('upload');
    setActionError(null);
    setActionNotice(null);
    try {
      const res = await api.uploadDataset(selectedFile, targetCol);
      setFeature(undefined);
      setOffset(0);
      setOutcome('all');
      setSelectedFile(null);
      setActionNotice(
        `Uploaded "${res.dataset_name}" (${res.n_rows} rows, ${res.n_features} features, id=${res.dataset_id}). Training is required before running model evaluations.`,
      );
      reload();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : 'Failed to upload CSV');
    } finally {
      setActionBusy(null);
    }
  };

  const handleLoadSample = async () => {
    if (actionBusy !== null) return;
    setActionBusy('sample');
    setActionError(null);
    setActionNotice(null);
    try {
      const res = await api.loadSampleDataset();
      setFeature(undefined);
      setOffset(0);
      setOutcome('all');
      setTargetCol('Outcome');
      setActionNotice(`Loaded sample dataset "${res.dataset_name}" (${res.n_rows} rows, status=${res.status}).`);
      reload();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : 'Failed to load sample dataset');
    } finally {
      setActionBusy(null);
    }
  };

  const handleLoadBrfss = async () => {
    if (actionBusy !== null) return;
    setActionBusy('brfss');
    setActionError(null);
    setActionNotice(null);
    try {
      const res = await api.loadBrfssDataset();
      setFeature(undefined);
      setOffset(0);
      setOutcome('all');
      setTargetCol(res.target ?? 'Diabetes_binary');
      setActionNotice(`Loaded CDC BRFSS 2015 "${res.dataset_name}" (${res.n_rows.toLocaleString()} rows, status=${res.status}).`);
      reload();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : 'Failed to load CDC BRFSS 2015 dataset');
    } finally {
      setActionBusy(null);
    }
  };

  const handleClear = async () => {
    if (actionBusy !== null) return;
    setActionBusy('clear');
    setActionError(null);
    setActionNotice(null);
    try {
      await api.clearDataset();
      setFeature(undefined);
      setOffset(0);
      setActionNotice('Active dataset cleared. Upload a CSV or load the sample dataset to continue.');
      reload();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : 'Failed to clear dataset');
    } finally {
      setActionBusy(null);
    }
  };

  const handleTrain = async () => {
    if (actionBusy !== null) return;
    setActionBusy('train');
    setActionError(null);
    setActionNotice(null);
    try {
      const res = await api.trainActiveDataset(true);
      setActionNotice(
        `Models trained on "${res.dataset_name}" (${res.n_train} train / ${res.n_test} test). Overview and downstream modules are now synchronized.`,
      );
      reload();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : 'Model training failed');
    } finally {
      setActionBusy(null);
    }
  };

  if (loading && !data) return <LoadingState />;
  if (error || !data) return <ErrorState message={error || 'Failed to load dataset explorer'} onRetry={reload} />;

  const meta = data.dataset_meta;

  const sourceControlCard = (
    <SectionCard
      title="Active Dataset Source &amp; Upload"
      subtitle="Upload a CSV dataset as the single source of truth, or load the reference Pima dataset."
      action={
        meta && (
          <span
            className={`rounded-md px-2.5 py-1 text-xs font-medium ${
              meta.status === 'trained'
                ? 'bg-emerald-50 text-emerald-800'
                : meta.status === 'training_required'
                  ? 'bg-amber-50 text-amber-800'
                  : 'bg-slate-100 text-slate-700'
            }`}
          >
            {meta.status === 'trained'
              ? 'Models Trained'
              : meta.status === 'training_required'
                ? 'Training Required'
                : 'No Dataset'}
          </span>
        )
      }
    >
      <div className="flex flex-wrap items-end gap-3">
        <div>
          <label className="block text-[11px] font-medium text-slate-600">CSV File (numeric features + binary 0/1 target)</label>
          <input
            type="file"
            accept=".csv,text/csv"
            onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
            className="mt-1 block text-xs text-slate-700 file:mr-2 file:rounded file:border file:border-slate-300 file:bg-slate-50 file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-slate-700"
          />
        </div>
        <div>
          <label className="block text-[11px] font-medium text-slate-600">Target Column</label>
          <input
            type="text"
            value={targetCol}
            onChange={(e) => setTargetCol(e.target.value)}
            className="mt-1 w-32 rounded-md border border-slate-300 px-2.5 py-1 text-xs text-slate-800"
          />
        </div>
        <button
          onClick={handleUpload}
          disabled={!selectedFile || actionBusy !== null}
          className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-40"
        >
          <Upload className="h-3.5 w-3.5" />
          {actionBusy === 'upload' ? 'Uploading...' : 'Upload CSV'}
        </button>
        <button
          onClick={handleLoadSample}
          disabled={actionBusy !== null}
          className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
        >
          <Database className="h-3.5 w-3.5" />
          {actionBusy === 'sample' ? 'Loading...' : 'Load Sample Pima Dataset'}
        </button>
        <button
          onClick={handleLoadBrfss}
          disabled={actionBusy !== null}
          className="inline-flex items-center gap-1.5 rounded-md border border-teal-300 bg-teal-50 px-3 py-1.5 text-xs font-medium text-teal-900 hover:bg-teal-100 disabled:opacity-40"
        >
          <Database className="h-3.5 w-3.5" />
          {actionBusy === 'brfss' ? 'Loading...' : 'Load CDC BRFSS 2015 (253k)'}
        </button>
        {meta && meta.status !== 'no_dataset' && (
          <>
            {meta.status === 'training_required' && (
              <button
                onClick={handleTrain}
                disabled={actionBusy !== null}
                className="inline-flex items-center gap-1.5 rounded-md bg-teal-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-teal-800 disabled:opacity-40"
              >
                <Play className="h-3.5 w-3.5" />
                {actionBusy === 'train' ? 'Training Models...' : 'Train Models on Dataset'}
              </button>
            )}
            <button
              onClick={handleClear}
              disabled={actionBusy !== null}
              className="inline-flex items-center gap-1.5 rounded-md border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-medium text-rose-800 hover:bg-rose-100 disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear Dataset
            </button>
          </>
        )}
      </div>
      {meta && meta.status !== 'no_dataset' && (
        <div className="mt-3 flex flex-wrap gap-4 font-mono text-[11px] text-slate-600">
          <span>Active: {meta.dataset_name}</span>
          <span>ID: {meta.dataset_id}</span>
          <span>SHA-256: {meta.dataset_sha256?.slice(0, 16)}...</span>
          <span>Target: {meta.target}</span>
        </div>
      )}
      {actionError && (
        <div className="mt-3 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
          {actionError}
        </div>
      )}
      {actionNotice && (
        <div className="mt-3 rounded-md border border-teal-200 bg-teal-50 px-3 py-2 text-xs text-teal-900">
          {actionNotice}
        </div>
      )}
    </SectionCard>
  );

  if (data.status === 'no_dataset' || !data.quality || !data.preview) {
    return (
      <div className="space-y-6">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Dataset Explorer</h1>
          <p className="mt-1 text-sm text-slate-600">
            Upload a CSV dataset or load the reference Pima Indians Diabetes dataset to begin.
          </p>
        </div>
        {sourceControlCard}
        <SectionCard title="No Active Dataset">
          <p className="text-xs text-slate-600">
            No dataset is currently loaded. Upload a valid CSV file above or click{' '}
            <strong>Load Sample Pima Dataset</strong> to inspect schema, distributions, and train models.
          </p>
        </SectionCard>
      </div>
    );
  }

  const {
    quality,
    feature_specs = {},
    descriptive_stats = [],
    invalid_zeros = [],
    histogram = [],
    correlation_matrix = [],
    observations,
    preview,
  } = data;
  const feats = data.features ?? [];
  const targetName = data.target ?? 'Outcome';
  const activeFeature = data.selected_feature ?? feats[0] ?? '';
  const totalMissing = Object.values(quality.missing_values).reduce((a, b) => a + b, 0);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Dataset Explorer</h1>
        <p className="mt-1 text-sm text-slate-600">
          Schema audit, missing-value analysis, feature distributions, and data preview for{' '}
          <span className="font-medium text-slate-800">{meta?.dataset_name}</span>.
        </p>
      </div>

      {sourceControlCard}

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <MetricCard label="Rows" value={quality.n_rows} accent="navy" />
        <MetricCard label="Columns" value={quality.n_cols} sublabel={`${feats.length} features + ${targetName}`} accent="slate" />
        <MetricCard label="Explicit NaN Cells" value={totalMissing} sublabel="Missing numeric cells" accent="teal" />
        <MetricCard label="Duplicate Rows" value={quality.duplicate_rows} accent="slate" />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="Invalid-Zero Analysis (Hidden Missing Values)"
          subtitle={
            invalid_zeros.length > 0
              ? 'Zeros in physiological columns (Glucose, BloodPressure, SkinThickness, Insulin, BMI) are imputed inside the pipeline.'
              : 'No Pima physiological zero-as-missing columns detected in this dataset schema.'
          }
        >
          {invalid_zeros.length > 0 ? (
            <>
              <InvalidZeroBarChart data={invalid_zeros} />
              <p className="mt-2 text-xs text-slate-500">
                Valid zeros preserved:{' '}
                <code className="rounded bg-slate-100 px-1">Pregnancies = 0</code> ({quality.valid_zero_counts.Pregnancies ?? 0} rows).
              </p>
            </>
          ) : (
            <p className="text-xs text-slate-500">
              All {feats.length} input features are treated as valid numeric measurements with median imputation for NaNs.
            </p>
          )}
        </SectionCard>

        <SectionCard
          title="Feature Distribution by Outcome"
          subtitle="Invalid physiological zeros excluded from histogram bins."
          action={
            <select
              value={activeFeature}
              onChange={(e) => setFeature(e.target.value)}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-800"
            >
              {feats.map((f) => (
                <option key={f} value={f}>{f}</option>
              ))}
            </select>
          }
        >
          <OutcomeHistogramChart data={histogram} xLabel={`${activeFeature} (${feature_specs[activeFeature]?.unit || ''})`} />
        </SectionCard>
      </div>

      <SectionCard
        title="Feature Descriptions &amp; Descriptive Statistics"
        subtitle={`Raw CSV statistics across all ${quality.n_rows} rows`}
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Feature</th>
                <th className="px-2 py-2 font-medium">Dtype</th>
                <th className="px-2 py-2 font-medium">Unit</th>
                <th className="px-2 py-2 font-medium">Mean</th>
                <th className="px-2 py-2 font-medium">Std</th>
                <th className="px-2 py-2 font-medium">Min</th>
                <th className="px-2 py-2 font-medium">Median</th>
                <th className="pl-2 py-2 font-medium">Max</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {descriptive_stats.map((row) => (
                <tr key={row.feature}>
                  <td className="py-2 pr-3 font-medium text-slate-900">{row.feature}</td>
                  <td className="px-2 py-2 font-mono text-slate-500">{quality.dtypes[row.feature]}</td>
                  <td className="px-2 py-2 text-slate-600">{feature_specs[row.feature]?.unit || 'numeric'}</td>
                  <td className="px-2 py-2 font-mono">{formatFixed(row.mean, 2)}</td>
                  <td className="px-2 py-2 font-mono">{formatFixed(row.std, 2)}</td>
                  <td className="px-2 py-2 font-mono">{formatFixed(row.min, 2)}</td>
                  <td className="px-2 py-2 font-mono">{formatFixed(row.median, 2)}</td>
                  <td className="pl-2 py-2 font-mono">{formatFixed(row.max, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <SectionCard title="Pairwise Pearson Correlation Matrix" subtitle="Computed with invalid zeros excluded">
            <CorrelationHeatmap matrix={correlation_matrix} />
          </SectionCard>
        </div>

        <SectionCard title="Automated Dataset Observations" subtitle="Computed directly from dataset statistics">
          {observations && (
            <ul className="list-disc space-y-2 pl-4 text-xs leading-relaxed text-slate-700">
              <li>
                <strong>Class Balance:</strong> {observations.positive_pct}% of records are positive
                ({quality.class_counts['1'] ?? 0} positive vs {quality.class_counts['0'] ?? 0} negative).
              </li>
              {observations.top_zero_feature && (
                <li>
                  <strong>Highest Zero-Missingness:</strong> {observations.top_zero_feature.feature} has{' '}
                  {observations.top_zero_feature.zero_count} invalid zeros ({formatFixed(observations.top_zero_feature.zero_pct, 1)}%).
                </li>
              )}
              {observations.mean_glucose_pos !== null && observations.mean_glucose_neg !== null && (
                <li>
                  <strong>Measured Glucose Mean:</strong> {observations.mean_glucose_pos} mg/dL in positive group vs{' '}
                  {observations.mean_glucose_neg} mg/dL in negative group.
                </li>
              )}
              {observations.age_min !== null && observations.age_max !== null && (
                <li>
                  <strong>Age Range:</strong> {observations.age_min}–{observations.age_max} years (median {observations.age_median}).
                </li>
              )}
            </ul>
          )}
        </SectionCard>
      </div>

      <SectionCard
        title="Data Preview &amp; Filtering"
        subtitle={`Showing ${preview.rows.length} of ${preview.total_filtered} matching rows`}
        action={
          <div className="flex items-center gap-2 text-xs">
            <label className="text-slate-600">{targetName}:</label>
            <select
              value={outcome}
              onChange={(e) => {
                setOutcome(e.target.value as 'all' | '0' | '1');
                setOffset(0);
              }}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-800"
            >
              <option value="all">All ({quality.n_rows})</option>
              <option value="0">Negative (0)</option>
              <option value="1">Positive (1)</option>
            </select>
          </div>
        }
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                {[...feats, targetName].map((col) => (
                  <th key={col} className="px-2 py-2 font-medium">{col}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {preview.rows.map((row, idx) => (
                <tr key={idx} className="hover:bg-slate-50">
                  {[...feats, targetName].map((col) => (
                    <td key={col} className="px-2 py-1.5 font-mono text-slate-700">
                      {row[col] === null || row[col] === undefined ? 'NaN' : row[col]}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-3 flex items-center justify-between text-xs text-slate-600">
          <span>
            Rows {preview.total_filtered === 0 ? 0 : offset + 1}–{Math.min(offset + limit, preview.total_filtered)} of{' '}
            {preview.total_filtered}
          </span>
          <div className="flex gap-2">
            <button
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - limit))}
              className="rounded border border-slate-300 px-2.5 py-1 disabled:opacity-40"
            >
              Previous
            </button>
            <button
              disabled={offset + limit >= preview.total_filtered}
              onClick={() => setOffset(offset + limit)}
              className="rounded border border-slate-300 px-2.5 py-1 disabled:opacity-40"
            >
              Next
            </button>
          </div>
        </div>
      </SectionCard>
    </div>
  );
}
