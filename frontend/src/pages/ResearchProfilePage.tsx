import { Database, Download } from 'lucide-react';
import { ArchitectureDiagram } from '../components/ArchitectureDiagram';
import { Disclaimer } from '../components/Disclaimer';
import type { PageId } from '../components/Layout';
import { ErrorState, LoadingState, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';

function fmtStat(v: number | Record<string, number> | null | undefined): string {
  if (typeof v === 'number' && Number.isFinite(v)) return v.toFixed(3);
  if (v && typeof v === 'object' && typeof v.roc_auc === 'number' && Number.isFinite(v.roc_auc)) return v.roc_auc.toFixed(3);
  return '—';
}

function fmtNum(v: number | null | undefined, digits = 3): string {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '—';
}

export function ResearchProfilePage({ onNavigate }: { onNavigate?: (p: PageId) => void }) {
  const { data, loading, error, reload } = useAsync((signal) => api.getResearchProfile(signal), []);

  if (loading) return <LoadingState />;
  if (error || !data) return <ErrorState message={error || 'Failed to load research profile'} onRetry={reload} />;

  const isTrained = data.status === 'trained' || Object.keys(data.models ?? {}).length > 0;
  const totalRecords = isTrained ? data.n_train + data.n_test : (data.n_records ?? 0);
  const analyses = data.analyses;
  const calibration = analyses?.calibration;
  const robustness = analyses?.robustness;
  const efficiency = analyses?.efficiency;
  const drift_baseline = analyses?.drift_baseline;
  const vision_lab = analyses?.vision_lab;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Research Profile &amp; Technical Contributions
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Independent educational and research study for explainable diabetes risk modeling, synchronized with live backend experiments.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-[11px] text-slate-700">
            {data.experiment_id ?? (data.status === 'training_required' ? 'Training Required' : 'No Active Dataset')}
          </span>
          {isTrained && (
            <>
              <a
                href={api.researchProfileExportUrl('json')}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" /> JSON
              </a>
              <a
                href={api.researchProfileExportUrl('pdf')}
                className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
              >
                <Download className="h-3.5 w-3.5" /> PDF
              </a>
            </>
          )}
        </div>
      </div>

      {!isTrained && (
        <SectionCard
          title={data.status === 'training_required' ? 'Dataset Loaded — Model Training Required' : 'No Active Dataset Loaded'}
          subtitle="Experimental metrics and benchmark tables will populate once a dataset is loaded and trained."
        >
          <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-slate-700">
            <p>
              {data.status === 'training_required'
                ? `Active dataset "${data.dataset_name ?? 'Uploaded CSV'}" (${totalRecords} records) is loaded, but models have not been trained yet.`
                : 'No active dataset is currently loaded. Upload a CSV or load the sample Pima dataset in Dataset Explorer to populate live experimental metrics.'}
            </p>
            {onNavigate && (
              <button
                onClick={() => onNavigate('explorer')}
                className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
              >
                <Database className="h-3.5 w-3.5" /> Go to Dataset Explorer
              </button>
            )}
          </div>
        </SectionCard>
      )}

      <Disclaimer variant="full" />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="1. Research Objective">
          <p className="text-xs leading-relaxed text-slate-700">
            Design and implement a reproducible, leakage-free machine learning pipeline and interactive analytics
            dashboard for diabetes risk estimation on tabular clinical records, emphasizing transparent model comparison,
            probability calibration, threshold trade-offs, and post-hoc explainability.
          </p>
        </SectionCard>

        <SectionCard title="2. Problem Statement">
          <p className="text-xs leading-relaxed text-slate-700">
            Early screening for metabolic risk often suffers from delayed detection, while naive ML notebooks frequently
            introduce data leakage (imputing or scaling before train/test splitting) and omit calibration, subgroup
            variance, and uncertainty reporting. This prototype addresses those methodological gaps end-to-end.
          </p>
        </SectionCard>

        <SectionCard title="3. Dataset Description">
          <p className="text-xs leading-relaxed text-slate-700">
            <strong>Pima Indians Diabetes Database</strong> (National Institute of Diabetes and Digestive and Kidney
            Diseases; Smith et al., 1988). Contains {totalRecords} records ({data.n_train} train / {data.n_test} test),
            8 numeric physiological/demographic features, and 1 binary target (
            <code className="rounded bg-slate-100 px-1">Outcome</code>). All subjects are women aged 21+ of Pima Indian
            heritage. Preprocessing pipeline: <code className="rounded bg-slate-100 px-1">{data.preprocessing_version}</code>.
          </p>
        </SectionCard>

        <SectionCard title="4. Data Preprocessing Methodology">
          <p className="text-xs leading-relaxed text-slate-700">
            Although the raw CSV has no explicit <code className="rounded bg-slate-100 px-1">NaN</code> cells, five
            columns (<code className="rounded bg-slate-100 px-1">Glucose</code>,{' '}
            <code className="rounded bg-slate-100 px-1">BloodPressure</code>,{' '}
            <code className="rounded bg-slate-100 px-1">SkinThickness</code>,{' '}
            <code className="rounded bg-slate-100 px-1">Insulin</code>,{' '}
            <code className="rounded bg-slate-100 px-1">BMI</code>) encode missingness as{' '}
            <code className="rounded bg-slate-100 px-1">0</code>. A custom{' '}
            <code className="rounded bg-slate-100 px-1">ZeroToNaN</code> transformer inside a scikit-learn{' '}
            <code className="rounded bg-slate-100 px-1">ColumnTransformer</code> converts those zeros to{' '}
            <code className="rounded bg-slate-100 px-1">NaN</code>, applies training-fold median imputation and{' '}
            <code className="rounded bg-slate-100 px-1">StandardScaler</code>, while preserving{' '}
            <code className="rounded bg-slate-100 px-1">Pregnancies = 0</code> as valid.
          </p>
        </SectionCard>

        <SectionCard title="5. Machine Learning Methodology">
          <p className="text-xs leading-relaxed text-slate-700">
            Three classifiers are trained with <code className="rounded bg-slate-100 px-1">class_weight="balanced"</code>{' '}
            to penalize missed positive cases: <strong>Logistic Regression</strong>, <strong>Random Forest</strong>, and{' '}
            <strong>RBF-kernel SVM</strong> wrapped in Platt-sigmoid calibration (
            <code className="rounded bg-slate-100 px-1">CalibratedClassifierCV</code>). Hyperparameters are tuned via{' '}
            {data.cv_folds != null ? `${data.cv_folds}-fold` : 'Stratified'} stratified cross-validation (refit on ROC-AUC) strictly on the{' '}
            {data.n_train > 0 ? `${data.n_train}-sample` : 'training'}
            training split.
          </p>
        </SectionCard>

        <SectionCard title="6. Explainable AI Approach">
          <p className="text-xs leading-relaxed text-slate-700">
            Global reliance is measured via held-out test permutation importance (ROC-AUC drop). Local explanations
            combine exact interventional Shapley values (enumerating all 256 coalitions relative to training medians),
            single-feature marginal effects, model-agreement checks, standardized Logistic Regression odds ratios, and
            what-if sensitivity curves. All explanations describe model behavior, not biological causation.
          </p>
        </SectionCard>

        <SectionCard title="7. Model Evaluation Strategy">
          <p className="text-xs leading-relaxed text-slate-700">
            {data.test_size != null
              ? `Stratified ${Math.round((1 - data.test_size) * 100)}/${Math.round(data.test_size * 100)} split (seed ${data.random_state}): ${data.n_train} training / ${data.n_test} held-out test records.`
              : 'Stratified train/test split (created upon model training).'}{' '}
            Evaluated using
            Accuracy, Precision, Recall, Specificity, F1-score, ROC-AUC, Brier score calibration curves, interactive
            threshold sweeps, train-vs-test generalization gap, and age-subgroup analysis.
          </p>
        </SectionCard>

        <SectionCard title="9. Research Contributions">
          <ul className="list-disc space-y-1 pl-4 text-xs leading-relaxed text-slate-700">
            <li>Leakage-free <code className="rounded bg-slate-100 px-1">Pipeline</code> + <code className="rounded bg-slate-100 px-1">ColumnTransformer</code> preserving valid zero pregnancies.</li>
            <li>Interactive threshold, calibration (Brier + reliability curve), and age-subgroup variance auditing.</li>
            <li>Exact 256-coalition interventional Shapley attribution and what-if sensitivity analysis.</li>
            <li>Decoupled FastAPI ML inference service and React + TypeScript + Vite research UI with CSV/PDF export.</li>
          </ul>
        </SectionCard>
      </div>

      <SectionCard
        title="Synchronized Experimental Summary (Measured vs. Simulated vs. Pending)"
        subtitle={`All metrics computed dynamically for experiment ${data.experiment_id}; evidence types are explicitly separated.`}
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Model</th>
                <th className="px-2 py-2 font-medium">
                  CV ROC-AUC <span className="ml-1 rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] text-emerald-700">Measured</span>
                </th>
                <th className="px-2 py-2 font-medium">
                  Test ROC-AUC <span className="ml-1 rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] text-emerald-700">Measured</span>
                </th>
                <th className="px-2 py-2 font-medium">
                  Brier Score <span className="ml-1 rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] text-emerald-700">Measured</span>
                </th>
                <th className="px-2 py-2 font-medium">
                  Latency (ms) <span className="ml-1 rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] text-emerald-700">Measured</span>
                </th>
                <th className="pl-2 py-2 font-medium">
                  Noise 0.20 AUC <span className="ml-1 rounded bg-amber-50 px-1.5 py-0.5 text-[10px] text-amber-800">Simulated</span>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {Object.entries(data.models ?? {}).map(([name, m]) => (
                <tr key={name}>
                  <td className="py-2.5 pr-3 font-medium text-slate-900">{name}</td>
                  <td className="px-2 py-2.5 font-mono">
                    {fmtStat(m?.cv_mean)} ± {fmtStat(m?.cv_std)}
                  </td>
                  <td className="px-2 py-2.5 font-mono font-semibold">{fmtNum(m?.test_metrics?.roc_auc, 3)}</td>
                  <td className="px-2 py-2.5 font-mono">
                    {fmtNum(calibration?.models?.[name]?.brier_score, 4)}
                  </td>
                  <td className="px-2 py-2.5 font-mono">
                    {fmtNum(efficiency?.models?.[name]?.single_latency_median_ms, 3)}
                  </td>
                  <td className="pl-2 py-2.5 font-mono">
                    {fmtNum(robustness?.models?.[name]?.noise_0_2_roc_auc, 3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-4 grid grid-cols-1 gap-3 text-xs md:grid-cols-2">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-800">Baseline Covariate Drift (Train vs. Test)</span>
              <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700">
                {(drift_baseline?.evidence_type ?? 'measured').toUpperCase()}
              </span>
            </div>
            <p className="mt-1 text-slate-600">
              Status: <span className="font-mono font-medium text-slate-800">{drift_baseline?.summary?.overall_status ?? '—'}</span>{' '}
              | Max PSI: <span className="font-mono">{fmtNum(drift_baseline?.summary?.max_psi, 4)}</span> | KS shifted:{' '}
              <span className="font-mono">{drift_baseline?.summary?.n_ks_shifted ?? '—'}</span>
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-800">DiaPredict Vision Lab (APTOS 2019 DR)</span>
              <span
                className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                  vision_lab?.evidence_type === 'ready'
                    ? 'bg-emerald-50 text-emerald-700'
                    : 'bg-slate-200 text-slate-700'
                }`}
              >
                {(vision_lab?.evidence_type ?? 'pending').toUpperCase()}
              </span>
            </div>
            <p className="mt-1 text-slate-600">{vision_lab?.note ?? 'APTOS 2019 dataset and checkpoint status unavailable.'}</p>
          </div>
        </div>
      </SectionCard>

      <SectionCard
        title="8. Technical Architecture"
        subtitle="End-to-end data flow from raw CSV to FastAPI inference and React/Vite analytics dashboard"
      >
        <ArchitectureDiagram />
        <div className="mt-3 flex flex-wrap gap-4 font-mono text-[11px] text-slate-500">
          <span>Trained UTC: {data.trained_at_utc ?? 'Pending training'}</span>
          <span>Python: {data.environment?.python ?? '—'}</span>
          <span>scikit-learn: {data.environment?.['scikit-learn'] ?? '—'}</span>
          <span>Dataset SHA-256: {data.dataset_sha256 ? `${data.dataset_sha256.slice(0, 16)}...` : 'None'}</span>
        </div>
      </SectionCard>

      <SectionCard
        title="10. Limitations &amp; Future Research"
        subtitle="Current constraints and Potential Research Extensions (proposed future directions, not yet implemented)"
      >
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div>
            <h3 className="text-xs font-semibold text-slate-900">Current Limitations</h3>
            <ul className="mt-2 list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700">
              <li>Single demographic cohort (768 Pima women aged 21+); lacks external generalizability.</li>
              <li>Heavy zero-missingness in Insulin (48.7%) and SkinThickness (29.6%).</li>
              <li>Small test split (154) produces wide metric variance across subgroups.</li>
              <li>Not clinically validated; model probabilities are not medical risk percentages.</li>
            </ul>
          </div>
          <div>
            <h3 className="text-xs font-semibold text-slate-900">Potential Research Extensions</h3>
            <ul className="mt-2 list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700">
              <li><strong>External dataset validation:</strong> Evaluate trained pipelines on multi-center cohorts (e.g., NHANES).</li>
              <li><strong>Model calibration and uncertainty estimation:</strong> Isotonic/conformal prediction intervals beyond Platt scaling.</li>
              <li><strong>Fairness and subgroup performance analysis:</strong> Multi-attribute intersectional auditing on larger cohorts.</li>
              <li><strong>Explainable AI comparison:</strong> Benchmark TreeSHAP/KernelSHAP vs. permutation and counterfactual explanations.</li>
              <li><strong>Lightweight model deployment:</strong> ONNX/quantized edge inference benchmarking.</li>
              <li><strong>Privacy-aware health analytics:</strong> Differential privacy or federated learning across clinical sites.</li>
            </ul>
          </div>
        </div>
      </SectionCard>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="11. Developer Information">
          <p className="text-xs leading-relaxed text-slate-700">
            <strong>Shivansh Dubey</strong>
            <br />
            B.Tech, Electronics and Computer Science
            <br />
            Bhilai Institute of Technology, Durg, Chhattisgarh, India
          </p>
          <p className="mt-2 text-xs text-slate-500">
            Independent educational and research software. Not affiliated with or endorsed by any clinical body.
          </p>
        </SectionCard>

        <SectionCard title="12. References and Acknowledgements">
          <ul className="list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-slate-700">
            <li>
              Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., &amp; Johannes, R.S. (1988).{' '}
              <em>Using the ADAP learning algorithm to forecast the onset of diabetes mellitus.</em> Proc. Symposium on
              Computer Applications and Medical Care (NIDDK Pima Indians Diabetes Database).
            </li>
            <li>
              Reference problem framing inspired by{' '}
              <a
                href="https://github.com/ahmetcankaraoglan/Diabetes-Prediction-using-Machine-Learning"
                target="_blank"
                rel="noreferrer"
                className="font-medium text-teal-800 underline"
              >
                ahmetcankaraoglan/Diabetes-Prediction-using-Machine-Learning
              </a>{' '}
              (independent re-implementation; no code copied).
            </li>
          </ul>
        </SectionCard>
      </div>
    </div>
  );
}
