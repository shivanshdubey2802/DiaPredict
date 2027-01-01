import { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CalibrationCurveChart, HorizontalAttributionChart, WhatIfLineChart } from '../charts/ResearchCharts';
import { ErrorState, LoadingState, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';
import { formatFixed, formatMeanStd, formatSignedFixed } from '../utils/format';

const DEFAULT_MODELS = ['Random Forest', 'Logistic Regression', 'SVM (RBF)'];
const DEFAULT_FEATURES = [
  'Pregnancies',
  'Glucose',
  'BloodPressure',
  'SkinThickness',
  'Insulin',
  'BMI',
  'DiabetesPedigreeFunction',
  'Age',
];

export function ExplainableAIPage() {
  const [tab, setTab] = useState<'global' | 'local' | 'uncertainty' | 'coefficients'>('global');
  const [modelName, setModelName] = useState('Random Forest');
  const [nRepeats, setNRepeats] = useState(20);
  const [globalRequested, setGlobalRequested] = useState(false);
  const [uncertaintyBand, setUncertaintyBand] = useState(0.1);

  const [selectedTestIdx, setSelectedTestIdx] = useState<number | null>(null);
  const [patient, setPatient] = useState<Record<string, number>>({});
  const [whatIfFeature, setWhatIfFeature] = useState('');

  const testRecordsQuery = useAsync(
    (signal) => api.getTestRecords(30, signal),
    [],
    true,
  );

  const activeModels = useMemo(
    () => (testRecordsQuery.data?.models?.length ? testRecordsQuery.data.models : DEFAULT_MODELS),
    [testRecordsQuery.data],
  );
  const activeFeatures = useMemo(
    () => (testRecordsQuery.data?.features_schema?.length ? testRecordsQuery.data.features_schema : DEFAULT_FEATURES),
    [testRecordsQuery.data],
  );
  const activeRanges = testRecordsQuery.data?.ranges ?? {};

  // Synchronize selected model, test record, and what-if feature whenever active dataset changes
  useEffect(() => {
    if (activeModels.length > 0 && !activeModels.includes(modelName)) {
      setModelName(activeModels[0]);
    }
  }, [activeModels, modelName]);

  useEffect(() => {
    const records = testRecordsQuery.data?.records;
    if (records && records.length > 0) {
      const stillValid = selectedTestIdx !== null && records.some((r) => r.test_index === selectedTestIdx);
      if (!stillValid) {
        setSelectedTestIdx(records[0].test_index);
        setPatient(records[0].features);
      }
    }
    if (activeFeatures.length > 0 && (!whatIfFeature || !activeFeatures.includes(whatIfFeature))) {
      setWhatIfFeature(activeFeatures.includes('Glucose') ? 'Glucose' : activeFeatures[0]);
    }
  }, [testRecordsQuery.data, activeFeatures, selectedTestIdx, whatIfFeature]);

  const globalQuery = useAsync(
    (signal) => api.getGlobalExplain(modelName, nRepeats, signal),
    [modelName, nRepeats, testRecordsQuery.data?.dataset_id],
    tab === 'global' && globalRequested && activeModels.includes(modelName),
  );
  const coefficientsQuery = useAsync(
    (signal) => api.getLrCoefficients(signal),
    [testRecordsQuery.data?.dataset_id],
    tab === 'coefficients',
  );
  const uncertaintyQuery = useAsync(
    (signal) => api.getUncertainty(uncertaintyBand, signal),
    [uncertaintyBand, testRecordsQuery.data?.dataset_id],
    tab === 'uncertainty',
  );

  const selectedRecord = useMemo(
    () => testRecordsQuery.data?.records.find((r) => r.test_index === selectedTestIdx) ?? null,
    [testRecordsQuery.data, selectedTestIdx],
  );

  const isHypothetical = useMemo(() => {
    if (!selectedRecord) return true;
    return activeFeatures.some(
      (f) => Number(patient[f] ?? 0) !== Number(selectedRecord.features[f] ?? 0),
    );
  }, [patient, selectedRecord, activeFeatures]);

  const localReady =
    tab === 'local' &&
    activeModels.includes(modelName) &&
    activeFeatures.length > 0 &&
    Object.keys(patient).length > 0 &&
    Boolean(whatIfFeature) &&
    activeFeatures.includes(whatIfFeature);

  const localQuery = useAsync(
    (signal) =>
      api.getLocalExplain(
        {
          patient,
          model_name: modelName,
          threshold: 0.5,
          what_if_feature: whatIfFeature,
        },
        signal,
      ),
    [patient, modelName, whatIfFeature, testRecordsQuery.data?.dataset_id],
    localReady,
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Explainable AI (XAI)</h1>
          <p className="mt-1 text-sm text-slate-600">
            Model-level feature reliance, exact interventional Shapley attributions, and sensitivity analysis. These
            explain model behavior only and do not establish medical causation.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={modelName}
            onChange={(e) => setModelName(e.target.value)}
            className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800"
          >
            {activeModels.map((m) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="flex flex-wrap gap-2 border-b border-slate-200">
        {[
          { id: 'global' as const, label: 'Global: Permutation Importance' },
          { id: 'local' as const, label: 'Local: Shapley & What-If' },
          { id: 'uncertainty' as const, label: 'Uncertainty & Calibration' },
          { id: 'coefficients' as const, label: 'Logistic Regression Coefficients' },
        ].map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`border-b-2 px-4 py-2 text-xs font-semibold transition-colors ${
              tab === t.id
                ? 'border-slate-900 text-slate-900'
                : 'border-transparent text-slate-500 hover:text-slate-800'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === 'global' && (
        <>
          {!globalRequested ? (
            <SectionCard
              title="Global Permutation Feature Importance"
              subtitle="Computes ROC-AUC drop on the held-out test split (n=154) and caches by model version, dataset hash, and repeats."
            >
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex items-center gap-3 text-xs text-slate-700">
                  <span>Permutation Repeats: <strong>{nRepeats}</strong></span>
                  <input
                    type="range"
                    min={5}
                    max={40}
                    step={5}
                    value={nRepeats}
                    onChange={(e) => setNRepeats(Number(e.target.value))}
                    className="w-28 accent-slate-900"
                  />
                </div>
                <button
                  onClick={() => setGlobalRequested(true)}
                  className="rounded-md bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                >
                  Compute / Load Permutation Importance
                </button>
              </div>
            </SectionCard>
          ) : globalQuery.loading && !globalQuery.data ? (
            <LoadingState message="Computing permutation importance (cached by model & dataset version)..." />
          ) : globalQuery.error || !globalQuery.data ? (
            <ErrorState message={globalQuery.error || 'Failed to load global XAI'} onRetry={globalQuery.reload} />
          ) : globalQuery.data.selected_importance.length === 0 ? (
            <SectionCard title="Global Permutation Feature Importance">
              <p className="text-xs text-slate-600">No feature importance records returned for this configuration.</p>
            </SectionCard>
          ) : (
            <div className="space-y-6">
              <SectionCard
                title={`${modelName}: Permutation Feature Importance (Test Set)`}
                subtitle={`${globalQuery.data.note} Error bars show ±1 SD across ${globalQuery.data.n_repeats} repeats. ${globalQuery.data.cached ? '(Served from backend cache)' : '(Computed live & cached)'}`}
                action={
                  <div className="flex items-center gap-2 text-xs">
                    <span>Repeats: {nRepeats}</span>
                    <input
                      type="range"
                      min={5}
                      max={40}
                      step={5}
                      value={nRepeats}
                      onChange={(e) => setNRepeats(Number(e.target.value))}
                      className="w-28 accent-slate-900"
                    />
                  </div>
                }
              >
                <HorizontalAttributionChart
                  data={globalQuery.data.selected_importance}
                  dataKey="importance_mean"
                  errorKey="importance_std"
                  xLabel="Mean decrease in test ROC-AUC (±1 SD)"
                />
                {globalQuery.data.sampled && (
                  <p className="mt-3 rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-[11px] text-slate-600">
                    <strong>Sampling Disclosure:</strong> Evaluated on a stratified subsample of{' '}
                    {globalQuery.data.eval_n_samples} of {globalQuery.data.n_total_test} held-out test records (
                    {globalQuery.data.n_repeats} permutation repeats) so interactive analysis completes reliably.
                  </p>
                )}
              </SectionCard>

              <SectionCard
                title="Cross-Model Feature Importance Comparison"
                subtitle={`Comparing permutation importance across ${activeModels.join(', ')}`}
              >
                <ResponsiveContainer width="100%" height={300}>
                  <BarChart data={globalQuery.data.cross_model_comparison} margin={{ top: 10, right: 16, left: 0, bottom: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="feature" tick={{ fontSize: 10 }} interval={0} angle={-15} textAnchor="end" />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend verticalAlign="top" height={28} />
                    {Object.keys(globalQuery.data.cross_model_comparison[0] ?? {})
                      .filter((k) => k !== 'feature')
                      .map((mKey, i) => (
                        <Bar key={mKey} dataKey={mKey} fill={['#1e3a5f', '#0f766e', '#be123c', '#7c3aed'][i % 4]} />
                      ))}
                  </BarChart>
                </ResponsiveContainer>
              </SectionCard>
            </div>
          )}
        </>
      )}

      {tab === 'local' && (
        <div className="space-y-6">
          <SectionCard
            title="Held-Out Test Record &amp; What-If Simulation Controls"
            subtitle="Select an actual held-out test record to explain its prediction, or modify inputs below to run hypothetical What-If simulations."
            action={
              testRecordsQuery.data?.records && (
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={selectedTestIdx ?? ''}
                    onChange={(e) => {
                      const idx = Number(e.target.value);
                      const rec = testRecordsQuery.data?.records.find((r) => r.test_index === idx);
                      if (rec) {
                        setSelectedTestIdx(idx);
                        setPatient(rec.features);
                      }
                    }}
                    className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-800"
                  >
                    {testRecordsQuery.data.records.map((r) => (
                      <option key={r.test_index} value={r.test_index}>
                        Test Row #{r.test_index} · Actual: {r.actual_label}
                      </option>
                    ))}
                  </select>
                  {isHypothetical && selectedRecord && (
                    <button
                      type="button"
                      onClick={() => setPatient(selectedRecord.features)}
                      className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      Reset to Test Row #{selectedRecord.test_index}
                    </button>
                  )}
                </div>
              )
            }
          >
            {selectedRecord && (
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs">
                <span>
                  <strong>Reference Record:</strong> Test Row #{selectedRecord.test_index} · Actual Dataset Label:{' '}
                  <span className="font-semibold text-slate-900">{selectedRecord.actual_label}</span>
                </span>
                <span
                  className={`rounded px-2 py-0.5 text-[11px] font-semibold ${
                    isHypothetical ? 'bg-amber-100 text-amber-900' : 'bg-teal-50 text-teal-800'
                  }`}
                >
                  {isHypothetical ? 'Hypothetical What-If Simulation (Not a Real Patient Outcome)' : 'Exact Held-Out Test Record'}
                </span>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {activeFeatures.map((f) => {
                const rng = activeRanges[f];
                const step = f === 'DiabetesPedigreeFunction' ? 0.05 : f === 'BMI' ? 0.5 : 1;
                return (
                  <div key={f}>
                    <label className="block text-[11px] font-semibold text-slate-700" title={rng ? `Range: ${rng.min}–${rng.max}` : undefined}>
                      {f}
                    </label>
                    <input
                      type="number"
                      step={step}
                      value={patient[f] ?? rng?.median ?? 0}
                      onChange={(e) =>
                        setPatient((prev) => ({
                          ...prev,
                          [f]: Number(e.target.value),
                        }))
                      }
                      className="mt-1 w-full rounded border border-slate-300 px-2 py-1 font-mono text-xs"
                    />
                  </div>
                );
              })}
            </div>
          </SectionCard>

          {localQuery.loading && !localQuery.data ? (
            <LoadingState />
          ) : localQuery.error || !localQuery.data ? (
            <ErrorState message={localQuery.error || 'Failed to compute local XAI'} onRetry={localQuery.reload} />
          ) : (
            <div className="space-y-6">
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <SectionCard
                  title={`${localQuery.data.shapley.is_exact === false ? 'Approximate' : 'Exact Interventional'} Shapley Attribution (${modelName})`}
                  subtitle={localQuery.data.shapley.method}
                >
                  <HorizontalAttributionChart
                    data={localQuery.data.shapley.contributions}
                    dataKey="shapley_value"
                    diverging
                    xLabel="Exact Shapley contribution (baseline -> prediction)"
                  />
                  <p className="mt-2 text-xs text-slate-600">
                    Baseline score: <span className="font-mono font-semibold">{formatFixed(localQuery.data.shapley?.base_value, 3)}</span>{' '}
                    → Predicted score: <span className="font-mono font-semibold">{formatFixed(localQuery.data.shapley?.prediction, 3)}</span>.
                  </p>
                </SectionCard>

                <SectionCard
                  title="Model Agreement Check"
                  subtitle={
                    localQuery.data.unanimous
                      ? 'All three models agree on the thresholded classification for this profile.'
                      : 'Models disagree on this profile; prediction uncertainty is elevated.'
                  }
                >
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500">
                        <th className="py-2 pr-3 font-medium">Model</th>
                        <th className="px-2 py-2 font-medium">Score</th>
                        <th className="pl-2 py-2 font-medium">Classification</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {localQuery.data.model_agreement.map((m) => (
                        <tr key={m.model}>
                          <td className="py-2.5 pr-3 font-medium text-slate-900">{m.model}</td>
                          <td className="px-2 py-2.5 font-mono">{formatFixed(m.probability, 3)}</td>
                          <td className="pl-2 py-2.5 text-slate-700">{m.label}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </SectionCard>
              </div>

              <SectionCard
                title={`Feature Sensitivity (What-If Curve): ${whatIfFeature}`}
                subtitle={localQuery.data.what_if.note}
                action={
                  <select
                    value={whatIfFeature}
                    onChange={(e) => setWhatIfFeature(e.target.value)}
                    className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-800"
                  >
                    {activeFeatures.map((f) => (
                      <option key={f} value={f}>{f}</option>
                    ))}
                  </select>
                }
              >
                <WhatIfLineChart
                  points={localQuery.data.what_if.points}
                  feature={localQuery.data.what_if.feature}
                  unit={localQuery.data.what_if.unit}
                  currentValue={localQuery.data.what_if.current_value}
                />
              </SectionCard>
            </div>
          )}
        </div>
      )}

      {tab === 'uncertainty' && (
        <>
          {uncertaintyQuery.loading && !uncertaintyQuery.data ? (
            <LoadingState />
          ) : uncertaintyQuery.error || !uncertaintyQuery.data ? (
            <ErrorState message={uncertaintyQuery.error || 'Failed to load uncertainty analysis'} onRetry={uncertaintyQuery.reload} />
          ) : (
            <div className="space-y-6">
              <SectionCard
                title="Calibration Curve &amp; Reliability Comparison"
                subtitle="Raw/Platt-scaled model probability score vs. observed positive fraction on held-out test data (n=154). Model probability is NOT a clinically calibrated probability."
              >
                <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
                  <div className="lg:col-span-2">
                    <CalibrationCurveChart calibration={uncertaintyQuery.data.calibration.models} />
                  </div>
                  <div className="space-y-3">
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                      <h3 className="text-xs font-semibold text-slate-900">Brier Scores (Lower = Better)</h3>
                      <div className="mt-2 space-y-1.5 text-xs">
                        {Object.entries(uncertaintyQuery.data.calibration.models).map(([name, info]) => (
                          <div key={name} className="flex justify-between">
                            <span className="text-slate-700">{name}</span>
                            <span className="font-mono font-semibold text-slate-900">{formatFixed(info?.brier_score, 4)}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                    <p className="text-xs leading-relaxed text-slate-600">
                      {uncertaintyQuery.data.calibration.note} No synthetic confidence intervals are added.
                    </p>
                  </div>
                </div>
              </SectionCard>

              <SectionCard
                title="Probability Distribution &amp; Uncertain Prediction Identification"
                subtitle={`Symmetric margin band |p - 0.50| <= ${uncertaintyBand.toFixed(2)} (scores in ${uncertaintyQuery.data.uncertainty.band_range[0]}–${uncertaintyQuery.data.uncertainty.band_range[1]})`}
                action={
                  <div className="flex items-center gap-2 text-xs">
                    <span>Band ±{uncertaintyBand.toFixed(2)}</span>
                    <input
                      type="range"
                      min={0.05}
                      max={0.25}
                      step={0.05}
                      value={uncertaintyBand}
                      onChange={(e) => setUncertaintyBand(Number(e.target.value))}
                      className="w-28 accent-slate-900"
                    />
                  </div>
                }
              >
                <ResponsiveContainer width="100%" height={270}>
                  <BarChart data={uncertaintyQuery.data.uncertainty.probability_histogram} margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend verticalAlign="top" height={28} />
                    {Object.keys(uncertaintyQuery.data.uncertainty.models ?? {}).map((mKey, i) => (
                      <Bar key={mKey} dataKey={mKey} fill={['#1e3a5f', '#0f766e', '#be123c', '#7c3aed'][i % 4]} />
                    ))}
                  </BarChart>
                </ResponsiveContainer>

                <div className="mt-4 overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500">
                        <th className="py-2 pr-3 font-medium">Model</th>
                        <th className="px-2 py-2 font-medium">Uncertain Samples</th>
                        <th className="px-2 py-2 font-medium">Uncertain (%)</th>
                        <th className="px-2 py-2 font-medium">Mean Entropy (bits)</th>
                        <th className="pl-2 py-2 font-medium">Score Mean ± SD</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {Object.entries(uncertaintyQuery.data.uncertainty.models).map(([name, info]) => (
                        <tr key={name}>
                          <td className="py-2 pr-3 font-medium text-slate-900">{name}</td>
                          <td className="px-2 py-2 font-mono">{info.uncertain_count} / {info.n_test}</td>
                          <td className="px-2 py-2 font-mono">{info.uncertain_pct}%</td>
                          <td className="px-2 py-2 font-mono">{formatFixed(info?.mean_entropy_bits, 3)}</td>
                          <td className="pl-2 py-2 font-mono">
                            {formatMeanStd(info?.mean_probability, info?.std_probability, 3)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="mt-3 text-xs text-slate-600">
                  <strong>Cross-model disagreement at threshold 0.50:</strong>{' '}
                  {uncertaintyQuery.data.uncertainty.cross_model_disagreement_count} of 154 test samples (
                  {uncertaintyQuery.data.uncertainty.cross_model_disagreement_pct}%).{' '}
                  {uncertaintyQuery.data.uncertainty.note}
                </p>
              </SectionCard>
            </div>
          )}
        </>
      )}

      {tab === 'coefficients' && (
        <>
          {coefficientsQuery.loading && !coefficientsQuery.data ? (
            <LoadingState message="Loading Logistic Regression coefficients..." />
          ) : coefficientsQuery.error || !coefficientsQuery.data ? (
            <ErrorState message={coefficientsQuery.error || 'Failed to load coefficients'} onRetry={coefficientsQuery.reload} />
          ) : (
            <div className="space-y-6">
              <SectionCard
                title="Logistic Regression Signed Standardized Coefficients"
                subtitle="Per 1 standard deviation increase after training-median imputation and scaling"
              >
                <HorizontalAttributionChart
                  data={coefficientsQuery.data.lr_coefficients}
                  dataKey="coefficient"
                  diverging
                  xLabel="Standardized log-odds coefficient (signed)"
                />
                <div className="mt-4 overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500">
                        <th className="py-2 pr-3 font-medium">Feature</th>
                        <th className="px-2 py-2 font-medium">Signed Coefficient</th>
                        <th className="px-2 py-2 font-medium">Direction of Association</th>
                        <th className="pl-2 py-2 font-medium">Odds Ratio per 1 SD</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {coefficientsQuery.data.lr_coefficients.map((c) => (
                        <tr key={c.feature}>
                          <td className="py-2 pr-3 font-medium text-slate-900">{c.feature}</td>
                          <td className="px-2 py-2 font-mono">{formatSignedFixed(c.coefficient, 4)}</td>
                          <td className="px-2 py-2">
                            <span
                              className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                                c.coefficient >= 0 ? 'bg-rose-50 text-rose-800' : 'bg-teal-50 text-teal-800'
                              }`}
                            >
                              {c.coefficient >= 0 ? 'Positive (raises model score)' : 'Negative (lowers model score)'}
                            </span>
                          </td>
                          <td className="pl-2 py-2 font-mono">{formatFixed(c.odds_ratio_per_SD, 4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="mt-3 text-xs text-slate-500">
                  These coefficients describe linear associations learned by the Logistic Regression model on standardized
                  features (holding other inputs fixed); they do <strong>not</strong> establish medical or biological causation.
                </p>
              </SectionCard>
            </div>
          )}
        </>
      )}
    </div>
  );
}
