import { useState } from 'react';
import { AlertTriangle, ArrowRight, Database, Play, Upload } from 'lucide-react';
import { OutcomePieChart } from '../charts/ResearchCharts';
import { ErrorState, LoadingState, MetricCard, SectionCard } from '../components/UI';
import type { PageId } from '../components/Layout';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';
import { formatFixed } from '../utils/format';

function formatUtcTimestamp(iso: string | null | undefined): string {
  if (!iso) return 'Not available';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${d.toLocaleString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    timeZone: 'UTC',
  })} UTC`;
}

export function OverviewPage({ onNavigate }: { onNavigate: (p: PageId) => void }) {
  const { data, loading, error, reload } = useAsync((signal) => api.getOverview(signal), []);
  const [training, setTraining] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);

  const handleTrainNow = async () => {
    setTraining(true);
    setTrainError(null);
    try {
      await api.trainActiveDataset(true);
      reload();
    } catch (e) {
      setTrainError(e instanceof Error ? e.message : 'Training failed');
    } finally {
      setTraining(false);
    }
  };

  if (loading) return <LoadingState />;
  if (error || !data) return <ErrorState message={error || 'Failed to load overview'} onRetry={reload} />;

  // State A: No dataset uploaded
  if (data.status === 'no_dataset' || !data.dataset) {
    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900">DiaPredict – Research Overview</h1>
            <p className="mt-1 text-sm text-slate-600">
              Active Dataset: <span className="font-semibold text-slate-800">No active dataset</span>
            </p>
          </div>
          <span className="rounded-md border border-slate-200 bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700">
            No Active Dataset
          </span>
        </div>
        <SectionCard
          title="No Active Dataset Loaded"
          subtitle="Upload a CSV dataset in Dataset Explorer to compute statistics and train models."
        >
          <p className="text-xs leading-relaxed text-slate-600">
            No dataset is currently active. Upload a valid CSV file with numeric clinical features and a binary{' '}
            <code className="rounded bg-slate-100 px-1">0/1</code> target column, or load the reference Pima Indians
            Diabetes dataset.
          </p>
          <div className="mt-4 flex flex-wrap gap-3">
            <button
              onClick={() => onNavigate('explorer')}
              className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800"
            >
              <Upload className="h-3.5 w-3.5" /> Go to Dataset Explorer
            </button>
            <button
              onClick={async () => {
                await api.loadSampleDataset();
                reload();
              }}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <Database className="h-3.5 w-3.5" /> Load Sample Pima Dataset
            </button>
            <button
              onClick={async () => {
                await api.loadBrfssDataset();
                reload();
              }}
              className="inline-flex items-center gap-1.5 rounded-md border border-teal-300 bg-teal-50 px-3.5 py-2 text-xs font-medium text-teal-900 hover:bg-teal-100"
            >
              <Database className="h-3.5 w-3.5" /> Load CDC BRFSS 2015 (253k)
            </button>
          </div>
        </SectionCard>
      </div>
    );
  }

  const { dataset, provenance, best_model, best_metrics, models, status, quality, preprocessing, split } = data;
  const negPct = dataset.negative_pct ?? Number((100 - (Number(dataset.positive_pct) || 0)).toFixed(2));
  const aucValues = models.map((m) => Number(m.roc_auc)).filter((v) => Number.isFinite(v));
  const aucMin = aucValues.length ? formatFixed(Math.min(...aucValues), 3) : '—';
  const aucMax = aucValues.length ? formatFixed(Math.max(...aucValues), 3) : '—';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            DiaPredict – Research Overview
          </h1>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-600">
            <span>
              Active Dataset: <strong className="text-slate-900">{dataset.dataset_name}</strong>
            </span>
            <span className="font-mono text-slate-500">({provenance?.source_file ?? 'uploaded.csv'})</span>
            <span
              className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${
                dataset.source_type === 'Built-in'
                  ? 'bg-slate-100 text-slate-700'
                  : 'bg-teal-50 text-teal-800'
              }`}
            >
              {dataset.source_type ?? (provenance?.is_sample ? 'Built-in' : 'Uploaded')}
            </span>
            <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[11px] font-medium text-emerald-800">
              Dataset Active
            </span>
            {dataset.uploaded_at_utc && (
              <span className="font-mono text-slate-500">
                · Uploaded: {formatUtcTimestamp(dataset.uploaded_at_utc)}
              </span>
            )}
            {dataset.activated_at_utc && (
              <span className="font-mono text-slate-500">
                · Activated: {formatUtcTimestamp(dataset.activated_at_utc)}
              </span>
            )}
            {status === 'trained' && data.trained_at_utc && (
              <span className="font-mono text-teal-800">
                · Model Trained: {formatUtcTimestamp(data.trained_at_utc)}
              </span>
            )}
          </div>
        </div>
        {status === 'trained' && dataset.n_train !== null && dataset.n_test !== null ? (
          <span className="rounded-md border border-slate-200 bg-white px-3 py-1 font-mono text-xs text-slate-600">
            {split?.strategy ?? 'Stratified split'}: {dataset.n_train} train / {dataset.n_test} test · Seed {dataset.random_state}
          </span>
        ) : (
          <span className="rounded-md border border-amber-200 bg-amber-50 px-3 py-1 text-xs font-medium text-amber-800">
            Model Status: Training Required
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Total Records"
          value={dataset.total}
          sublabel={`${dataset.n_features} features · Target: ${dataset.target ?? 'Outcome'}`}
          accent="navy"
        />
        <MetricCard
          label="Positive Class"
          value={`${dataset.positive} (${dataset.positive_pct}%)`}
          sublabel={`${dataset.target ?? 'Outcome'} = 1`}
          accent="red"
        />
        <MetricCard
          label="Negative Class"
          value={`${dataset.negative} (${negPct}%)`}
          sublabel={`${dataset.target ?? 'Outcome'} = 0`}
          accent="teal"
        />
        {status === 'trained' && best_metrics && best_model ? (
          <MetricCard
            label="Top Test ROC-AUC"
            value={formatFixed(best_metrics.roc_auc, 3)}
            sublabel={`${best_model} (held-out n=${dataset.n_test})`}
            accent="navy"
          />
        ) : (
          <MetricCard
            label="Model Status"
            value="Training Required"
            sublabel="Train models on active dataset"
            accent="slate"
          />
        )}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="lg:col-span-2">
          {status === 'trained' ? (
            <SectionCard
              title="Held-Out Test Performance Summary (Threshold = 0.50)"
              subtitle={`Best model by ROC-AUC: ${best_model}. Computed live for ${dataset.dataset_name}.`}
            >
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-medium">Model</th>
                      <th className="px-2 py-2 font-medium">Accuracy</th>
                      <th className="px-2 py-2 font-medium">Precision</th>
                      <th className="px-2 py-2 font-medium">Recall</th>
                      <th className="px-2 py-2 font-medium">F1-score</th>
                      <th className="px-2 py-2 font-medium">ROC-AUC</th>
                      <th className="pl-2 py-2 font-medium">Specificity</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {models.map((m) => (
                      <tr key={m.model} className={m.model === best_model ? 'bg-teal-50/40 font-medium' : ''}>
                        <td className="py-2.5 pr-3 text-slate-900">
                          {m.model}
                          {m.model === best_model && (
                            <span className="ml-2 rounded bg-teal-100 px-1.5 py-0.5 text-[10px] font-semibold text-teal-800">
                              Top AUC
                            </span>
                          )}
                        </td>
                        <td className="px-2 py-2.5 font-mono">{formatFixed(m.accuracy, 3)}</td>
                        <td className="px-2 py-2.5 font-mono">{formatFixed(m.precision, 3)}</td>
                        <td className="px-2 py-2.5 font-mono">{formatFixed(m.recall, 3)}</td>
                        <td className="px-2 py-2.5 font-mono">{formatFixed(m.f1, 3)}</td>
                        <td className="px-2 py-2.5 font-mono font-semibold text-slate-900">{formatFixed(m.roc_auc, 3)}</td>
                        <td className="pl-2 py-2.5 font-mono">{formatFixed(m.specificity, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {best_model && best_metrics && (
                <p className="mt-3 text-xs leading-relaxed text-slate-600">
                  <strong>Best-Model Selection Rationale:</strong> On the {dataset.n_test}-record held-out test split,{' '}
                  <strong>{best_model}</strong> leads by ROC-AUC ({formatFixed(best_metrics.roc_auc, 3)}, recall{' '}
                  {formatFixed(best_metrics.recall, 3)}, precision {formatFixed(best_metrics.precision, 3)}), while all three
                  classifiers span ROC-AUC {aucMin}–{aucMax}. All pipelines use{' '}
                  <code className="rounded bg-slate-100 px-1">class_weight="balanced"</code> and leakage-free
                  training-split preprocessing.
                </p>
              )}
            </SectionCard>
          ) : (
            <SectionCard
              title="Model Training Required"
              subtitle="Previous model metrics have been invalidated because the active dataset changed."
            >
              <p className="text-xs leading-relaxed text-slate-700">
                Statistics above reflect the active dataset (<strong>{dataset.dataset_name}</strong>, {dataset.total}{' '}
                records, {dataset.n_features} features). Clicking below runs a{' '}
                {split?.strategy ?? 'stratified 80/20 train/test split'} (seed {split?.random_state ?? 42}) and trains
                Logistic Regression, Random Forest, and RBF-SVM via {split?.cv_folds ?? 5}-fold cross-validation.
              </p>
              {training && (
                <div className="mt-3 rounded-md border border-teal-200 bg-teal-50 px-3 py-2 text-xs text-teal-900">
                  Splitting active dataset and fitting Logistic Regression, Random Forest, and RBF-SVM...
                </div>
              )}
              {trainError && (
                <div className="mt-3 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                  {trainError}
                </div>
              )}
              <div className="mt-4 flex flex-wrap gap-3">
                <button
                  onClick={handleTrainNow}
                  disabled={training}
                  className="inline-flex items-center gap-1.5 rounded-md bg-teal-700 px-3.5 py-2 text-xs font-medium text-white hover:bg-teal-800 disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" />
                  {training ? 'Training Models...' : 'Train Models on Active Dataset'}
                </button>
                <button
                  onClick={() => onNavigate('explorer')}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  Inspect in Dataset Explorer
                </button>
              </div>
            </SectionCard>
          )}
        </div>

        <SectionCard title="Class Distribution" subtitle={`Target (${dataset.target ?? 'Outcome'}) balance across ${dataset.total} records`}>
          <OutcomePieChart
            positive={dataset.positive}
            negative={dataset.negative}
            distribution={dataset.class_distribution}
          />
        </SectionCard>
      </div>

      {quality && preprocessing && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <SectionCard
            title="Dataset Quality Summary"
            subtitle="Computed directly from the active dataset"
          >
            <div className="grid grid-cols-3 gap-3 text-xs">
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                <div className="text-slate-500">Explicit NaNs</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-slate-900">{quality.explicit_nans}</div>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                <div className="text-slate-500">Duplicate Rows</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-slate-900">{quality.duplicate_rows}</div>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                <div className="text-slate-500">Invalid Zeros</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-slate-900">{quality.invalid_zero_total}</div>
              </div>
            </div>
            {quality.warnings.length > 0 && (
              <ul className="mt-3 space-y-1.5 text-xs text-amber-900">
                {quality.warnings.map((w, i) => (
                  <li key={i} className="flex items-start gap-1.5 rounded bg-amber-50 px-2.5 py-1.5">
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700" />
                    <span>{w}</span>
                  </li>
                ))}
              </ul>
            )}
          </SectionCard>

          <SectionCard
            title="Preprocessing &amp; Feature Scope"
            subtitle={`Pipeline: ${preprocessing.version}`}
          >
            <p className="text-xs leading-relaxed text-slate-700">{preprocessing.summary}</p>
            <div className="mt-3 space-y-1.5 text-xs">
              <div>
                <span className="text-slate-500">Active Features ({dataset.n_features}):</span>{' '}
                <span className="font-mono text-slate-900">{(dataset.features ?? []).join(', ')}</span>
              </div>
              <div>
                <span className="text-slate-500">Zero-as-Missing Columns:</span>{' '}
                <span className="font-mono text-slate-900">
                  {preprocessing.zero_invalid.length ? preprocessing.zero_invalid.join(', ') : 'None'}
                </span>
              </div>
            </div>
          </SectionCard>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {provenance && (
          <SectionCard title="Dataset Provenance" subtitle="Active dataset metadata and SHA-256 fingerprint">
            <dl className="grid grid-cols-1 gap-2 text-xs sm:grid-cols-2">
              <div>
                <dt className="text-slate-500">Dataset</dt>
                <dd className="font-medium text-slate-900">{provenance.dataset_name}</dd>
              </div>
              <div>
                <dt className="text-slate-500">Source File</dt>
                <dd className="font-mono text-slate-900">{provenance.source_file}</dd>
              </div>
              <div>
                <dt className="text-slate-500">Records / Features / Target</dt>
                <dd className="font-mono text-slate-900">
                  {provenance.records} rows × {provenance.features} features → {provenance.target}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500">Dataset ID</dt>
                <dd className="font-mono text-slate-900">{provenance.dataset_id ?? 'Not available'}</dd>
              </div>
              <div className="sm:col-span-2">
                <dt className="text-slate-500">Citation / Source</dt>
                <dd className="text-slate-700">{provenance.citation}</dd>
              </div>
              <div className="sm:col-span-2">
                <dt className="text-slate-500">SHA-256 Hash</dt>
                <dd className="break-all font-mono text-[11px] text-slate-800">{provenance.sha256}</dd>
              </div>
            </dl>
          </SectionCard>
        )}

        <SectionCard title="Research Modules" subtitle="Explore data quality, model robustness, and explainability">
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {[
              { id: 'explorer' as PageId, title: 'Dataset Explorer', desc: 'Upload CSV, audit missingness & distributions' },
              { id: 'models' as PageId, title: 'Model Comparison', desc: 'Thresholding, calibration, fairness & exports' },
              { id: 'predict' as PageId, title: 'Risk Prediction', desc: 'Validated inputs & local feature attributions' },
              { id: 'research' as PageId, title: 'Research Profile', desc: 'Methodology, architecture & future extensions' },
            ].map((item) => (
              <button
                key={item.id}
                onClick={() => onNavigate(item.id)}
                className="flex items-center justify-between rounded-lg border border-slate-200 p-3 text-left transition hover:border-slate-400 hover:bg-slate-50"
              >
                <div>
                  <div className="text-xs font-semibold text-slate-900">{item.title}</div>
                  <div className="mt-0.5 text-[11px] text-slate-500">{item.desc}</div>
                </div>
                <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
              </button>
            ))}
          </div>
        </SectionCard>
      </div>
    </div>
  );
}
