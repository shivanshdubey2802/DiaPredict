import { useState } from 'react';
import { Download } from 'lucide-react';
import {
  CalibrationCurveChart,
  ConfusionMatrixGrid,
  ModelComparisonBarChart,
  RocCurveChart,
} from '../charts/ResearchCharts';
import { ErrorState, LoadingState, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';
import { formatFixed, formatMeanStd } from '../utils/format';

export function ModelComparisonPage() {
  const [threshold, setThreshold] = useState(0.5);
  const { data, loading, error, reload } = useAsync(() => api.evaluateModels(threshold), [threshold]);

  if (loading && !data) return <LoadingState />;
  if (error || !data) return <ErrorState message={error || 'Failed to evaluate models'} onRetry={reload} />;

  const models = data.models ?? [];
  if (models.length === 0) {
    return (
      <ErrorState
        message="No trained model evaluation metrics are available for the active dataset."
        onRetry={reload}
      />
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Model Comparison &amp; Research Evaluation
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            {data.cv_folds}-fold stratified CV on training split ({data.n_train} patients); evaluated once on held-out test split ({data.n_test} patients).
          </p>
        </div>
        <div className="flex items-center gap-2">
          <a
            href={api.exportUrl('csv')}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV Report
          </a>
          <a
            href={api.exportUrl('pdf')}
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
          >
            <Download className="h-3.5 w-3.5" />
            Export PDF Report
          </a>
        </div>
      </div>

      {/* Threshold Analysis */}
      <SectionCard
        title="Interactive Classification Threshold Analysis"
        subtitle="Adjusting the decision threshold trades false negatives (missed cases) against false positives (false alarms)."
        action={
          <div className="flex items-center gap-3">
            <span className="font-mono text-xs font-semibold text-slate-900">Threshold: {threshold.toFixed(2)}</span>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-40 accent-slate-900"
            />
          </div>
        }
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Model</th>
                <th className="px-2 py-2 font-medium">Accuracy</th>
                <th className="px-2 py-2 font-medium">Precision</th>
                <th className="px-2 py-2 font-medium">Recall</th>
                <th className="px-2 py-2 font-medium">F1</th>
                <th className="px-2 py-2 font-medium">Specificity</th>
                <th className="px-2 py-2 font-medium">ROC-AUC</th>
                <th className="px-2 py-2 font-medium">PR-AUC</th>
                <th className="px-2 py-2 font-medium">FN</th>
                <th className="pl-2 py-2 font-medium">FP</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {models.map((m) => (
                <tr key={m.model}>
                  <td className="py-2.5 pr-3 font-medium text-slate-900">{m.model}</td>
                  <td className="px-2 py-2.5 font-mono">{formatFixed(m.accuracy, 3)}</td>
                  <td className="px-2 py-2.5 font-mono">{formatFixed(m.precision, 3)}</td>
                  <td className="px-2 py-2.5 font-mono font-semibold text-teal-800">{formatFixed(m.recall, 3)}</td>
                  <td className="px-2 py-2.5 font-mono">{formatFixed(m.f1, 3)}</td>
                  <td className="px-2 py-2.5 font-mono">{formatFixed(m.specificity, 3)}</td>
                  <td className="px-2 py-2.5 font-mono">{formatFixed(m.roc_auc, 3)}</td>
                  <td className="px-2 py-2.5 font-mono">{formatFixed(m.pr_auc, 3)}</td>
                  <td className="px-2 py-2.5 font-mono text-amber-800">{m.fn ?? 'N/A'}</td>
                  <td className="pl-2 py-2.5 font-mono text-rose-800">{m.fp ?? 'N/A'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
          {models.map((m) => (
            <ConfusionMatrixGrid key={m.model} metrics={m} />
          ))}
        </div>
        <p className="mt-3 text-xs leading-relaxed text-slate-600">
          <strong>False Positives vs. False Negatives:</strong> Lowering the threshold increases recall (fewer false
          negatives) at the cost of lower precision and specificity (more false positives). ROC-AUC is threshold-invariant.
        </p>
      </SectionCard>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Metric Comparison (Held-Out Test)" subtitle={`Evaluated at threshold = ${formatFixed(threshold, 2)}`}>
          <ModelComparisonBarChart models={models} />
        </SectionCard>
        <SectionCard title="ROC Curves (Held-Out Test)" subtitle="Threshold-independent discrimination performance">
          <RocCurveChart rocCurves={data.roc_curves ?? {}} />
        </SectionCard>
      </div>

      {/* Calibration & Confidence */}
      <SectionCard
        title="Model Calibration &amp; Prediction Confidence"
        subtitle="Reliability curve and Brier score on held-out test data (lower Brier score = closer probability calibration)"
      >
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <CalibrationCurveChart calibration={data.calibration?.models ?? {}} />
          </div>
          <div className="space-y-3">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <h3 className="text-xs font-semibold text-slate-900">Brier Scores (Test Set)</h3>
              <div className="mt-2 space-y-1.5">
                {Object.entries(data.calibration?.models ?? {}).map(([name, info]) => (
                  <div key={name} className="flex justify-between text-xs">
                    <span className="text-slate-700">{name}</span>
                    <span className="font-mono font-semibold text-slate-900">{formatFixed(info?.brier_score, 4)}</span>
                  </div>
                ))}
              </div>
            </div>
            <p className="text-xs leading-relaxed text-slate-600">
              <strong>Predicted Probability vs. Clinical Risk:</strong> {data.calibration?.note ?? 'N/A'}
            </p>
          </div>
        </div>
      </SectionCard>

      {/* Model Robustness: CV + Train vs Test */}
      <SectionCard
        title="Model Robustness: Cross-Validation &amp; Generalization Gap"
        subtitle="5-fold stratified CV on training data (mean ± std) and train-vs-test comparison at current threshold"
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Model</th>
                <th className="px-2 py-2 font-medium">CV ROC-AUC (mean ± std)</th>
                <th className="px-2 py-2 font-medium">CV Recall (mean ± std)</th>
                <th className="px-2 py-2 font-medium">CV F1 (mean ± std)</th>
                <th className="px-2 py-2 font-medium">Train AUC</th>
                <th className="px-2 py-2 font-medium">Test AUC</th>
                <th className="pl-2 py-2 font-medium">AUC Gap (Train−Test)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {models.map((m) => {
                const rob = data.robustness?.models?.find((r) => r.model === m.model);
                return (
                  <tr key={m.model}>
                    <td className="py-2.5 pr-3 font-medium text-slate-900">{m.model}</td>
                    <td className="px-2 py-2.5 font-mono">
                      {formatMeanStd(m.cv_mean?.roc_auc, m.cv_std?.roc_auc, 3)}
                    </td>
                    <td className="px-2 py-2.5 font-mono">
                      {formatMeanStd(m.cv_mean?.recall, m.cv_std?.recall, 3)}
                    </td>
                    <td className="px-2 py-2.5 font-mono">
                      {formatMeanStd(m.cv_mean?.f1, m.cv_std?.f1, 3)}
                    </td>
                    <td className="px-2 py-2.5 font-mono">{formatFixed(rob?.train?.roc_auc, 3)}</td>
                    <td className="px-2 py-2.5 font-mono">{formatFixed(rob?.test?.roc_auc, 3)}</td>
                    <td className="pl-2 py-2.5 font-mono">{formatFixed(rob?.gap?.roc_auc, 3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </SectionCard>

      {/* Fairness & Subgroup Evaluation */}
      <SectionCard
        title="Fairness &amp; Subgroup Evaluation (Age Brackets on Test Set)"
        subtitle="Subgroup recall, precision, and false-positive rate (FPR). Small sample sizes are explicitly flagged."
      >
        <div className="mb-3 rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-900">
          {data.fairness?.caveat}
        </div>
        {(data.fairness?.subgroups?.length ?? 0) === 0 ? (
          <p className="text-xs text-slate-500">
            Age-bracket subgroup evaluation is not available for the active dataset schema.
          </p>
        ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Age Group</th>
                <th className="px-2 py-2 font-medium">Sample Size (Pos/Neg)</th>
                <th className="px-2 py-2 font-medium">RF Recall / Prec / FPR</th>
                <th className="px-2 py-2 font-medium">LR Recall / Prec / FPR</th>
                <th className="pl-2 py-2 font-medium">SVM Recall / Prec / FPR</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.fairness.subgroups.map((sg) => {
                const fmt = (name: string) => {
                  const mm = sg.models?.[name];
                  if (!mm) return '—';
                  return `${formatFixed(mm.recall, 2)} / ${formatFixed(mm.precision, 2)} / ${formatFixed(mm.false_positive_rate, 2)}`;
                };
                const svmKey = sg.models?.['SVM (RBF)'] ? 'SVM (RBF)' : 'SVM (Calibrated Linear)';
                return (
                  <tr key={sg.age_group}>
                    <td className="py-2.5 pr-3 font-medium text-slate-900">
                      {sg.age_group}
                      {sg.small_sample_flag && (
                        <span className="ml-2 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                          Small n
                        </span>
                      )}
                    </td>
                    <td className="px-2 py-2.5 font-mono">
                      {sg.n_samples} ({sg.n_positive}+ / {sg.n_negative}−)
                    </td>
                    <td className="px-2 py-2.5 font-mono">{fmt('Random Forest')}</td>
                    <td className="px-2 py-2.5 font-mono">{fmt('Logistic Regression')}</td>
                    <td className="pl-2 py-2.5 font-mono">{fmt(svmKey)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        )}
      </SectionCard>
    </div>
  );
}
