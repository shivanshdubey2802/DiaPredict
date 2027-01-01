import { useEffect, useState } from 'react';
import { AlertTriangle } from 'lucide-react';
import { HorizontalAttributionChart } from '../charts/ResearchCharts';
import { LoadingState, MetricCard, SectionCard } from '../components/UI';
import { api, ApiError } from '../services/api';
import type { PatientPayload, PredictResponse } from '../types/api';
import { formatFixed } from '../utils/format';

const FIELD_META: Array<{
  key: keyof PatientPayload;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  optional: boolean;
  defaultVal: number;
  help: string;
}> = [
  { key: 'Pregnancies', label: 'Pregnancies', unit: 'count', min: 0, max: 20, step: 1, optional: false, defaultVal: 3, help: 'Number of times pregnant (0 is valid).' },
  { key: 'Glucose', label: 'Glucose', unit: 'mg/dL', min: 20, max: 600, step: 1, optional: true, defaultVal: 117, help: '2-hour oral glucose tolerance test plasma glucose.' },
  { key: 'BloodPressure', label: 'Blood Pressure', unit: 'mm Hg', min: 20, max: 250, step: 1, optional: true, defaultVal: 72, help: 'Diastolic blood pressure.' },
  { key: 'SkinThickness', label: 'Skin Thickness', unit: 'mm', min: 1, max: 100, step: 1, optional: true, defaultVal: 29, help: 'Triceps skin-fold thickness.' },
  { key: 'Insulin', label: 'Insulin', unit: 'mu U/ml', min: 1, max: 1500, step: 1, optional: true, defaultVal: 125, help: '2-hour serum insulin.' },
  { key: 'BMI', label: 'BMI', unit: 'kg/m²', min: 10, max: 80, step: 0.1, optional: true, defaultVal: 32.3, help: 'Body mass index.' },
  { key: 'DiabetesPedigreeFunction', label: 'Diabetes Pedigree Function', unit: 'score', min: 0, max: 5, step: 0.01, optional: false, defaultVal: 0.37, help: 'Family history score.' },
  { key: 'Age', label: 'Age', unit: 'years', min: 1, max: 120, step: 1, optional: false, defaultVal: 29, help: 'Age in years (training cohort: women 21+).' },
];

const MODELS = ['Random Forest', 'Logistic Regression', 'SVM (RBF)'];

export function PredictionPage() {
  const [values, setValues] = useState<Record<keyof PatientPayload, string>>({
    Pregnancies: '3',
    Glucose: '117',
    BloodPressure: '72',
    SkinThickness: '29',
    Insulin: '125',
    BMI: '32.3',
    DiabetesPedigreeFunction: '0.37',
    Age: '29',
  });
  const [measured, setMeasured] = useState<Record<string, boolean>>({
    Glucose: true,
    BloodPressure: true,
    SkinThickness: true,
    Insulin: true,
    BMI: true,
  });
  const [schemaLoading, setSchemaLoading] = useState(true);
  const [trainingSchema, setTrainingSchema] = useState(false);
  const [schemaError, setSchemaError] = useState<string | null>(null);
  const [schema, setSchema] = useState<{
    status: string;
    is_pima: boolean;
    dataset_name?: string;
    target?: string;
    features: string[];
    models: string[];
    ranges: Record<string, { min: number; max: number; median: number }>;
  } | null>(null);
  const [dynamicValues, setDynamicValues] = useState<Record<string, string>>({});
  const [modelName, setModelName] = useState('Random Forest');
  const [threshold, setThreshold] = useState(0.5);
  const [submitting, setSubmitting] = useState(false);
  const [errors, setErrors] = useState<string[]>([]);
  const [result, setResult] = useState<PredictResponse | null>(null);

  const loadSchema = () => {
    setSchemaLoading(true);
    api
      .getPredictSchema()
      .then((s) => {
        setSchema(s);
        if (s.models.length > 0 && !s.models.includes(modelName)) {
          setModelName(s.models[0]);
        }
        if (!s.is_pima && s.features.length > 0) {
          const init: Record<string, string> = {};
          for (const f of s.features) {
            init[f] = String(s.ranges[f]?.median ?? 0);
          }
          setDynamicValues(init);
        }
      })
      .catch(() => setSchema(null))
      .finally(() => setSchemaLoading(false));
  };

  useEffect(() => {
    loadSchema();
  }, []);

  const handleDynamicSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!schema) return;
    setSubmitting(true);
    setErrors([]);
    const numericMap: Record<string, number> = {};
    for (const f of schema.features) {
      numericMap[f] = Number(dynamicValues[f] ?? 0);
    }
    try {
      const res = await api.predictDynamic(numericMap, modelName, threshold);
      setResult(res);
    } catch (err) {
      if (err instanceof ApiError && err.details) {
        setErrors(err.details);
      } else {
        setErrors([err instanceof Error ? err.message : 'Prediction request failed']);
      }
      setResult(null);
    } finally {
      setSubmitting(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setErrors([]);

    const payload: PatientPayload = {
      Pregnancies: Number(values.Pregnancies),
      Glucose: measured.Glucose ? Number(values.Glucose) : null,
      BloodPressure: measured.BloodPressure ? Number(values.BloodPressure) : null,
      SkinThickness: measured.SkinThickness ? Number(values.SkinThickness) : null,
      Insulin: measured.Insulin ? Number(values.Insulin) : null,
      BMI: measured.BMI ? Number(values.BMI) : null,
      DiabetesPedigreeFunction: Number(values.DiabetesPedigreeFunction),
      Age: Number(values.Age),
    };

    try {
      const res = await api.predict(payload, modelName, threshold);
      setResult(res);
    } catch (err) {
      if (err instanceof ApiError && err.details) {
        setErrors(err.details);
      } else {
        setErrors([err instanceof Error ? err.message : 'Prediction request failed']);
      }
      setResult(null);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Diabetes Risk Prediction</h1>
        <p className="mt-1 text-sm text-slate-600">
          Model-based educational risk estimation with validated clinical units and local feature attribution.
        </p>
      </div>

      {schemaLoading ? (
        <LoadingState message="Loading active model schema..." />
      ) : schema && schema.status !== 'ready' ? (
        <SectionCard
          title="Dataset &amp; Trained Model Required"
          subtitle="Load and train a dataset before running individual risk predictions."
        >
          <p className="text-xs text-slate-600">
            {schema.status === 'no_dataset'
              ? 'No active dataset is loaded. Load the sample Pima dataset or upload/train a dataset in Dataset Explorer.'
              : `Dataset "${schema.dataset_name ?? 'active'}" is loaded, but models have not been trained on it yet.`}
          </p>
          {schemaError && (
            <div className="mt-2 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
              {schemaError}
            </div>
          )}
          <div className="mt-3 flex flex-wrap gap-2">
            {schema.status === 'training_required' ? (
              <button
                type="button"
                disabled={trainingSchema}
                onClick={async () => {
                  setTrainingSchema(true);
                  setSchemaError(null);
                  try {
                    await api.trainActiveDataset(true);
                    loadSchema();
                  } catch (err) {
                    setSchemaError(err instanceof Error ? err.message : 'Model training failed');
                  } finally {
                    setTrainingSchema(false);
                  }
                }}
                className="rounded-md bg-teal-700 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
              >
                {trainingSchema ? 'Training Models...' : 'Train Models Now'}
              </button>
            ) : (
              <button
                type="button"
                onClick={async () => {
                  setSchemaLoading(true);
                  setSchemaError(null);
                  try {
                    await api.loadSampleDataset();
                    loadSchema();
                  } catch (err) {
                    setSchemaError(err instanceof Error ? err.message : 'Failed to load Pima dataset');
                    setSchemaLoading(false);
                  }
                }}
                className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
              >
                Load Sample Pima Dataset
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                window.location.hash = '#explorer';
              }}
              className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50"
            >
              Go to Dataset Explorer
            </button>
          </div>
        </SectionCard>
      ) : schema && !schema.is_pima ? (
        <SectionCard
          title={`Input Features (${schema.dataset_name ?? 'Active Model'})`}
          subtitle={`Using the active dataset's ${schema.features.length}-feature schema and trained models (never mixed with Pima weights).`}
        >
          <form onSubmit={handleDynamicSubmit} className="space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {schema.features.map((f) => {
                const r = schema.ranges[f];
                return (
                  <div key={f} className="rounded-lg border border-slate-200 bg-slate-50/50 p-3">
                    <label className="block text-xs font-semibold text-slate-800">{f}</label>
                    <input
                      type="number"
                      step="any"
                      value={dynamicValues[f] ?? '0'}
                      onChange={(e) => setDynamicValues((v) => ({ ...v, [f]: e.target.value }))}
                      className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900"
                    />
                    {r && (
                      <p className="mt-1 font-mono text-[10px] text-slate-500">
                        range: {r.min} – {r.max} (med {r.median})
                      </p>
                    )}
                  </div>
                );
              })}
            </div>
            <div className="grid grid-cols-1 gap-4 border-t border-slate-100 pt-4 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-semibold text-slate-800">Model</label>
                <select
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900"
                >
                  {schema.models.map((m) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
              </div>
              <div>
                <div className="flex justify-between text-xs font-semibold text-slate-800">
                  <span>Classification Threshold</span>
                  <span className="font-mono">{threshold.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.9}
                  step={0.05}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="mt-2.5 w-full accent-slate-900"
                />
              </div>
            </div>
            {errors.length > 0 && (
              <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                <div className="font-semibold">Input Validation Error</div>
                <ul className="mt-1 list-disc pl-4">
                  {errors.map((err, i) => (
                    <li key={i}>{err}</li>
                  ))}
                </ul>
              </div>
            )}
            <button
              type="submit"
              disabled={submitting}
              className="rounded-md bg-slate-900 px-5 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
            >
              {submitting ? 'Computing model estimate...' : 'Compute Model Estimate'}
            </button>
          </form>
        </SectionCard>
      ) : (
        <SectionCard
          title="Patient Measurement Input"
          subtitle="Defaults correspond to dataset medians. Uncheck optional measurements if unavailable (imputed with training median)."
        >
        <form onSubmit={handleSubmit} className="space-y-5">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            {FIELD_META.map((f) => {
              const isMeasured = !f.optional || measured[f.key];
              return (
                <div key={f.key} className="rounded-lg border border-slate-200 bg-slate-50/50 p-3">
                  <div className="flex items-center justify-between gap-2">
                    <label className="text-xs font-semibold text-slate-800">
                      {f.label} <span className="font-normal text-slate-500">({f.unit})</span>
                    </label>
                    {f.optional && (
                      <label className="flex items-center gap-1.5 text-[11px] text-slate-600">
                        <input
                          type="checkbox"
                          checked={measured[f.key]}
                          onChange={(e) => setMeasured((prev) => ({ ...prev, [f.key]: e.target.checked }))}
                          className="accent-slate-900"
                        />
                        Measured
                      </label>
                    )}
                  </div>
                  <input
                    type="number"
                    step={f.step}
                    min={f.min}
                    max={f.max}
                    disabled={!isMeasured}
                    value={values[f.key]}
                    onChange={(e) => setValues((prev) => ({ ...prev, [f.key]: e.target.value }))}
                    className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 disabled:bg-slate-100 disabled:text-slate-400"
                  />
                  <p className="mt-1 text-[11px] text-slate-500">{f.help}</p>
                </div>
              );
            })}
          </div>

          <div className="grid grid-cols-1 gap-4 border-t border-slate-100 pt-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-semibold text-slate-800">Model</label>
              <select
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900"
              >
                {MODELS.map((m) => (
                  <option key={m} value={m}>{m}</option>
                ))}
              </select>
            </div>
            <div>
              <div className="flex justify-between text-xs font-semibold text-slate-800">
                <span>Classification Threshold</span>
                <span className="font-mono">{threshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="mt-2.5 w-full accent-slate-900"
              />
            </div>
          </div>

          {errors.length > 0 && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
              <div className="font-semibold">Input Validation Error</div>
              <ul className="mt-1 list-disc pl-4">
                {errors.map((err, i) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="rounded-md bg-slate-900 px-5 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
          >
            {submitting ? 'Computing model estimate...' : 'Compute Model Estimate'}
          </button>
          <p className="text-[11px] text-slate-500">
            Educational estimate only — not clinically validated and not a medical diagnosis.
          </p>
        </form>
      </SectionCard>
      )}

      {result && (
        <div className="space-y-6">
          {result.warnings.length > 0 && (
            <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
              <div className="flex items-center gap-1.5 font-semibold">
                <AlertTriangle className="h-4 w-4" />
                <span>Input Notes</span>
              </div>
              <ul className="mt-1 list-disc pl-5">
                {result.warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <MetricCard
              label="Predicted Group"
              value={result.label}
              sublabel={`Threshold ≥ ${formatFixed(result.threshold, 2)}`}
              accent={result.prediction === 1 ? 'red' : 'teal'}
            />
            <MetricCard
              label="Model Probability Score"
              value={Number.isFinite(Number(result.probability)) ? `${(Number(result.probability) * 100).toFixed(1)}%` : '—'}
              sublabel={`${result.model_name} (not a clinical risk %)`}
              accent="navy"
            />
            {result.local_explanation && (
              <MetricCard
                label="Baseline (Median Profile)"
                value={Number.isFinite(Number(result.local_explanation.base_value)) ? `${(Number(result.local_explanation.base_value) * 100).toFixed(1)}%` : '—'}
                sublabel="Score when all inputs are training medians"
                accent="slate"
              />
            )}
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {result.local_explanation && (
              <SectionCard
                title="Local Explanation (Influential Features)"
                subtitle={result.local_explanation.method}
              >
                <HorizontalAttributionChart
                  data={result.local_explanation.contributions}
                  dataKey="shapley_value"
                  diverging
                  xLabel="Shapley contribution to P(diabetes)"
                />
                <p className="mt-2 text-[11px] text-slate-500">
                  Red bars increase the model score relative to the training-median baseline; teal bars decrease it.
                  This explains model behavior, not biological causation.
                </p>
              </SectionCard>
            )}

            <SectionCard title="All Models for This Input" subtitle="Cross-model score comparison">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-medium">Model</th>
                    <th className="px-2 py-2 font-medium">Model Score</th>
                    <th className="pl-2 py-2 font-medium">Classification</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {result.all_models.map((m) => (
                    <tr key={m.model}>
                      <td className="py-2.5 pr-3 font-medium text-slate-900">{m.model}</td>
                      <td className="px-2 py-2.5 font-mono">{formatFixed(m.probability, 3)}</td>
                      <td className="pl-2 py-2.5">
                        <span
                          className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                            m.prediction === 1 ? 'bg-rose-50 text-rose-800' : 'bg-teal-50 text-teal-800'
                          }`}
                        >
                          {m.label}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </SectionCard>
          </div>

          <SectionCard title="Input Comparison vs. Dataset Medians" subtitle="Observed training/dataset reference values">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-medium">Feature</th>
                    <th className="px-2 py-2 font-medium">Input Value</th>
                    <th className="px-2 py-2 font-medium">Median (No Diabetes)</th>
                    <th className="px-2 py-2 font-medium">Median (Diabetes)</th>
                    <th className="pl-2 py-2 font-medium">Dataset Range</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {result.dataset_comparison.map((row) => (
                    <tr key={row.feature}>
                      <td className="py-2 pr-3 font-medium text-slate-900">
                        {row.label} <span className="text-slate-400">({row.unit})</span>
                      </td>
                      <td className="px-2 py-2 font-mono">
                        {row.patient_value === null ? 'Imputed (median)' : row.patient_value}
                      </td>
                      <td className="px-2 py-2 font-mono">{row.median_negative}</td>
                      <td className="px-2 py-2 font-mono">{row.median_positive}</td>
                      <td className="pl-2 py-2 font-mono text-slate-500">
                        {row.dataset_min} – {row.dataset_max}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </SectionCard>
        </div>
      )}
    </div>
  );
}
