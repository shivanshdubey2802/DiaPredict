import { Download } from 'lucide-react';
import { ErrorState, LoadingState, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';
import { formatFixed, formatMeanStd } from '../utils/format';

export function ModelCardPage() {
  const { data, loading, error, reload } = useAsync(() => api.getModelCard(), []);

  if (loading) return <LoadingState />;
  if (error || !data) return <ErrorState message={error || 'Failed to load model card'} onRetry={reload} />;

  const cv = data.cv_methodology;
  const prep = data.preprocessing_details;
  const featureDescriptions = data.feature_descriptions ?? [];
  const metricEntries = Object.entries(data.performance_metrics ?? {});
  const versionHistory = data.version_history ?? [];
  const threshold = data.evaluation_threshold ?? 0.5;
  const isTrained = metricEntries.length > 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">{data.title}</h1>
          <p className="mt-1 text-sm text-slate-600">
            Structured documentation synchronized with the saved experiment, preprocessing pipeline, and live test metrics.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {isTrained ? (
            <>
              {data.model_version && (
                <span className="rounded-md border border-slate-200 bg-white px-2.5 py-1 font-mono text-[11px] text-slate-700">
                  {data.model_version}
                </span>
              )}
              {data.experiment_id && (
                <span className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-[11px] text-slate-600">
                  {data.experiment_id}
                </span>
              )}
              <a
                href={api.modelCardExportUrl('json')}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" /> JSON
              </a>
              <a
                href={api.modelCardExportUrl('pdf')}
                className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
              >
                <Download className="h-3.5 w-3.5" /> PDF
              </a>
            </>
          ) : (
            <span className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-600">
              Not Trained Yet
            </span>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Model Purpose">
          <p className="text-xs leading-relaxed text-slate-700">{data.model_purpose}</p>
        </SectionCard>
        <SectionCard title="Intended Use">
          <p className="text-xs leading-relaxed text-slate-700">{data.intended_use}</p>
        </SectionCard>
        <SectionCard title="Out-of-Scope Use">
          <p className="text-xs leading-relaxed text-rose-900">{data.out_of_scope_use}</p>
        </SectionCard>
        <SectionCard title="Evaluation &amp; CV Methodology">
          {!isTrained ? (
            <div className="space-y-2">
              <span className="inline-block rounded-md border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-800">
                Training Required
              </span>
              <p className="text-xs leading-relaxed text-slate-700">
                Train models on the active dataset to generate evaluation and cross-validation metadata.
              </p>
            </div>
          ) : (
            <>
              <p className="text-xs leading-relaxed text-slate-700">{data.evaluation_methodology}</p>
              <div className="mt-2.5 flex flex-wrap gap-2 font-mono text-[11px] text-slate-600">
                {cv?.split_strategy && (
                  <span className="rounded bg-slate-100 px-2 py-0.5">Split: {cv.split_strategy}</span>
                )}
                {cv?.cv_method && (
                  <span className="rounded bg-slate-100 px-2 py-0.5">
                    CV: {cv.cv_method} ({cv.cv_scoring ?? 'ROC-AUC'})
                  </span>
                )}
                {cv?.random_state != null && (
                  <span className="rounded bg-slate-100 px-2 py-0.5">Seed: {cv.random_state}</span>
                )}
                {cv?.held_out_status && (
                  <span className="rounded bg-teal-50 px-2 py-0.5 text-teal-800">
                    Held-Out Test: {cv.held_out_status}
                  </span>
                )}
              </div>
            </>
          )}
        </SectionCard>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Training Dataset Summary">
          <div className="grid grid-cols-1 gap-2.5 text-xs">
            <div>
              <span className="text-slate-500">Source:</span>{' '}
              <span className="font-medium text-slate-900">{data.training_dataset?.name ?? 'Not available'}</span>
            </div>
            <div>
              <span className="text-slate-500">Population:</span>{' '}
              <span className="font-medium text-slate-900">{data.training_dataset?.population ?? 'Not available'}</span>
            </div>
            <div>
              <span className="text-slate-500">Records / Split:</span>{' '}
              <span className="font-mono font-medium text-slate-900">
                {data.training_dataset?.records ?? 0} total (
                {data.training_dataset?.train_split != null && data.training_dataset?.test_split != null
                  ? `${data.training_dataset.train_split} train / ${data.training_dataset.test_split} test`
                  : 'split not yet created'}
                )
              </span>
            </div>
            <div>
              <span className="text-slate-500">Trained (UTC):</span>{' '}
              <span className="font-mono text-slate-800">{data.trained_at_utc ?? 'Not trained yet'}</span>
            </div>
          </div>
          <p className="mt-2 break-all font-mono text-[11px] text-slate-500">
            SHA-256: {data.training_dataset?.sha256 ?? 'Not available'}
          </p>
        </SectionCard>

        <SectionCard title="Preprocessing &amp; Missing-Value Handling">
          <div className="space-y-2 text-xs text-slate-700">
            <div>
              <span className="text-slate-500">Pipeline Version:</span>{' '}
              <span className="font-mono font-medium text-slate-900">
                {prep?.preprocessing_version ?? 'Not available'}
              </span>
            </div>
            <div>
              <span className="text-slate-500">Zero-as-Missing Columns:</span>{' '}
              <span className="font-mono text-slate-900">
                {prep?.zero_invalid_columns?.length ? prep.zero_invalid_columns.join(', ') : 'None'}
              </span>
            </div>
            <div>
              <span className="text-slate-500">Zero-Valid Columns:</span>{' '}
              <span className="font-mono text-slate-900">
                {prep?.zero_valid_columns?.length ? prep.zero_valid_columns.join(', ') : 'None'}
              </span>
            </div>
            <div>
              <span className="text-slate-500">Imputation &amp; Scaling:</span>{' '}
              <span>
                {prep ? `${prep.imputation}; ${prep.scaling}.` : 'Not available'}
              </span>
            </div>
          </div>
        </SectionCard>
      </div>

      <SectionCard title="Input Feature Specifications">
        {featureDescriptions.length === 0 ? (
          <p className="text-xs text-slate-500">No active dataset features loaded.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Feature</th>
                  <th className="px-2 py-2 font-medium">Unit</th>
                  <th className="px-2 py-2 font-medium">Valid Range</th>
                  <th className="px-2 py-2 font-medium">Zero Handling</th>
                  <th className="pl-2 py-2 font-medium">Description</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {featureDescriptions.map((f) => (
                  <tr key={f.name}>
                    <td className="py-2 pr-3 font-medium text-slate-900">
                      {f.label} <span className="font-mono text-[11px] text-slate-500">({f.name})</span>
                    </td>
                    <td className="px-2 py-2 font-mono text-slate-700">{f.unit}</td>
                    <td className="px-2 py-2 font-mono text-slate-700">
                      {f.bounds[0]}–{f.bounds[1]}
                    </td>
                    <td className="px-2 py-2 text-slate-700">{f.zero_handling}</td>
                    <td className="pl-2 py-2 text-slate-600">{f.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>

      <SectionCard
        title={`Cross-Validation vs. Held-Out Test Performance (Threshold = ${threshold.toFixed(2)})`}
        subtitle={
          isTrained
            ? `Model Version: ${data.model_version ?? 'Not available'} · Experiment: ${data.experiment_id ?? 'live'} · Dataset SHA-256: ${(data.training_dataset?.sha256 ?? '').slice(0, 12)}...`
            : 'Model training required on the active dataset'
        }
      >
        {!isTrained ? (
          <p className="text-xs text-slate-600">
            No trained model metrics are available for the active dataset yet. Train models in{' '}
            <strong>Dataset Explorer</strong> or <strong>Research Overview</strong> to populate held-out test metrics.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Model Algorithm</th>
                  <th className="px-2 py-2 font-medium">Tuned Hyperparameters</th>
                  <th className="px-2 py-2 font-medium">Train CV ROC-AUC</th>
                  <th className="px-2 py-2 font-medium">Test Accuracy</th>
                  <th className="px-2 py-2 font-medium">Precision</th>
                  <th className="px-2 py-2 font-medium">Recall</th>
                  <th className="px-2 py-2 font-medium">F1-score</th>
                  <th className="px-2 py-2 font-medium">Specificity</th>
                  <th className="pl-2 py-2 font-medium">Test ROC-AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {metricEntries.map(([name, m]) => {
                  const paramsStr = m.best_params && Object.keys(m.best_params).length > 0
                    ? Object.entries(m.best_params).map(([k, v]) => `${k}=${String(v)}`).join(', ')
                    : 'Default';
                  return (
                    <tr key={name}>
                      <td className="py-2.5 pr-3 font-medium text-slate-900">{name}</td>
                      <td className="px-2 py-2.5 font-mono text-[11px] text-slate-600">{paramsStr}</td>
                      <td className="px-2 py-2.5 font-mono">
                        {formatMeanStd(m.cv_roc_auc_mean, m.cv_roc_auc_std ?? 0, 3, 'Not available')}
                      </td>
                      <td className="px-2 py-2.5 font-mono">{formatFixed(m.accuracy, 3)}</td>
                      <td className="px-2 py-2.5 font-mono">{formatFixed(m.precision, 3)}</td>
                      <td className="px-2 py-2.5 font-mono">{formatFixed(m.recall, 3)}</td>
                      <td className="px-2 py-2.5 font-mono">{formatFixed(m.f1, 3)}</td>
                      <td className="px-2 py-2.5 font-mono">{formatFixed(m.specificity, 3)}</td>
                      <td className="pl-2 py-2.5 font-mono font-semibold">{formatFixed(m.roc_auc, 3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>

      <SectionCard
        title="Model Version History"
        subtitle="Historical trained model versions from the immutable experiment registry (never overwritten)"
      >
        {versionHistory.length === 0 ? (
          <p className="text-xs text-slate-500">No historical model versions recorded yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Model Version</th>
                  <th className="px-2 py-2 font-medium">Trained (UTC)</th>
                  <th className="px-2 py-2 font-medium">Dataset Hash</th>
                  <th className="px-2 py-2 font-medium">Seed</th>
                  <th className="px-2 py-2 font-medium">LR Test AUC</th>
                  <th className="px-2 py-2 font-medium">RF Test AUC (Recall)</th>
                  <th className="pl-2 py-2 font-medium">SVM Test AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {versionHistory.map((v, idx) => {
                  const lr = v.models?.['Logistic Regression'];
                  const rf = v.models?.['Random Forest'];
                  const svm = v.models?.['SVM (RBF)'] ?? v.models?.['SVM (Calibrated Linear)'];
                  return (
                    <tr key={v.experiment_id ?? idx} className={v.is_active ? 'bg-teal-50/40' : ''}>
                      <td className="py-2 pr-3 font-mono text-[11px] font-medium text-slate-900">
                        {v.model_version}
                        {v.is_active && (
                          <span className="ml-1.5 rounded bg-teal-100 px-1.5 py-0.5 font-sans text-[10px] font-semibold text-teal-800">
                            Active
                          </span>
                        )}
                      </td>
                      <td className="px-2 py-2 font-mono text-[11px] text-slate-600">{v.timestamp_utc}</td>
                      <td className="px-2 py-2 font-mono text-[11px] text-slate-600">
                        {v.dataset_sha256.slice(0, 12)}...
                      </td>
                      <td className="px-2 py-2 font-mono">{v.random_state ?? 'n/a'}</td>
                      <td className="px-2 py-2 font-mono">{formatFixed(lr?.test_roc_auc, 3)}</td>
                      <td className="px-2 py-2 font-mono">
                        {rf?.test_roc_auc != null
                          ? `${formatFixed(rf.test_roc_auc, 3)} (${formatFixed(rf.test_recall, 3)})`
                          : '—'}
                      </td>
                      <td className="pl-2 py-2 font-mono">{formatFixed(svm?.test_roc_auc, 3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Known Limitations">
          <ul className="list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700">
            {(data.known_limitations ?? []).map((item, i) => (
              <li key={i}>{item}</li>
            ))}
          </ul>
        </SectionCard>
        <SectionCard title="Ethical Considerations">
          <p className="text-xs leading-relaxed text-slate-700">{data.ethical_considerations}</p>
        </SectionCard>
      </div>
    </div>
  );
}
