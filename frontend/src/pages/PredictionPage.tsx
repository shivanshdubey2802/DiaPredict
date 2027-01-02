import { useCallback, useEffect, useMemo, useState } from 'react';
import { Activity, AlertTriangle, HeartPulse, Loader2, RotateCcw, ShieldAlert, UserCheck } from 'lucide-react';
import { HorizontalAttributionChart } from '../charts/ResearchCharts';
import { ErrorState, LoadingState, MetricCard, SectionCard } from '../components/UI';
import { api, ApiError } from '../services/api';
import type { PatientPayload, PredictResponse } from '../types/api';
import { formatFixed } from '../utils/format';

const PIMA_FIELD_META: Array<{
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

const BRFSS_EXPECTED_FEATURES = [
  'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
  'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
  'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
  'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income',
];

const BRFSS_AGE_OPTIONS = [
  { value: 1, label: '1 — 18 to 24 years' },
  { value: 2, label: '2 — 25 to 29 years' },
  { value: 3, label: '3 — 30 to 34 years' },
  { value: 4, label: '4 — 35 to 39 years' },
  { value: 5, label: '5 — 40 to 44 years' },
  { value: 6, label: '6 — 45 to 49 years' },
  { value: 7, label: '7 — 50 to 54 years' },
  { value: 8, label: '8 — 55 to 59 years' },
  { value: 9, label: '9 — 60 to 64 years' },
  { value: 10, label: '10 — 65 to 69 years' },
  { value: 11, label: '11 — 70 to 74 years' },
  { value: 12, label: '12 — 75 to 79 years' },
  { value: 13, label: '13 — 80 years or older' },
];

const BRFSS_GENHLTH_OPTIONS = [
  { value: 1, label: '1 — Excellent' },
  { value: 2, label: '2 — Very Good' },
  { value: 3, label: '3 — Good' },
  { value: 4, label: '4 — Fair' },
  { value: 5, label: '5 — Poor' },
];

const BRFSS_EDUCATION_OPTIONS = [
  { value: 1, label: '1 — Never attended / Kindergarten only' },
  { value: 2, label: '2 — Grades 1–8 (Elementary)' },
  { value: 3, label: '3 — Grades 9–11 (Some high school)' },
  { value: 4, label: '4 — Grade 12 / GED (High school graduate)' },
  { value: 5, label: '5 — College 1–3 years (Some college / tech)' },
  { value: 6, label: '6 — College 4+ years (College graduate)' },
];

const BRFSS_INCOME_OPTIONS = [
  { value: 1, label: '1 — Less than $10,000' },
  { value: 2, label: '2 — $10,000 to < $15,000' },
  { value: 3, label: '3 — $15,000 to < $20,000' },
  { value: 4, label: '4 — $20,000 to < $25,000' },
  { value: 5, label: '5 — $25,000 to < $35,000' },
  { value: 6, label: '6 — $35,000 to < $50,000' },
  { value: 7, label: '7 — $50,000 to < $75,000' },
  { value: 8, label: '8 — $75,000 or more' },
];

const BRFSS_BINARY_LABELS: Record<string, { label: string; help: string }> = {
  HighBP: { label: 'High Blood Pressure', help: 'Ever told by a doctor you have high BP' },
  HighChol: { label: 'High Cholesterol', help: 'Ever told your blood cholesterol is high' },
  CholCheck: { label: 'Cholesterol Check (5 yrs)', help: 'Checked cholesterol within past 5 years' },
  Stroke: { label: 'History of Stroke', help: 'Ever told you had a stroke' },
  HeartDiseaseorAttack: { label: 'Heart Disease / Attack', help: 'Coronary heart disease or myocardial infarction' },
  DiffWalk: { label: 'Difficulty Walking', help: 'Serious difficulty walking or climbing stairs' },
  Smoker: { label: 'Smoker (100+ cigarettes)', help: 'Smoked at least 100 cigarettes in lifetime' },
  PhysActivity: { label: 'Physical Activity', help: 'Exercise outside regular job in past 30 days' },
  Fruits: { label: 'Daily Fruit Intake', help: 'Consumes fruit 1 or more times per day' },
  Veggies: { label: 'Daily Vegetable Intake', help: 'Consumes vegetables 1 or more times per day' },
  HvyAlcoholConsump: { label: 'Heavy Alcohol Use', help: 'Adult men >14 drinks/wk or women >7 drinks/wk' },
  AnyHealthcare: { label: 'Healthcare Coverage', help: 'Has any kind of health care coverage' },
  NoDocbcCost: { label: 'Skipped Doctor (Cost)', help: 'Could not see a doctor due to cost in past 12 mos' },
};

const MODELS = ['Random Forest', 'Logistic Regression', 'SVM (RBF)'];

function defaultPimaValues(): Record<keyof PatientPayload, string> {
  return {
    Pregnancies: '3',
    Glucose: '117',
    BloodPressure: '72',
    SkinThickness: '29',
    Insulin: '125',
    BMI: '32.3',
    DiabetesPedigreeFunction: '0.37',
    Age: '29',
  };
}

function bmiCategory(bmi: number): { label: string; cls: string } {
  if (!Number.isFinite(bmi) || bmi <= 0) return { label: 'Invalid', cls: 'bg-rose-50 text-rose-700' };
  if (bmi < 18.5) return { label: 'Underweight', cls: 'bg-amber-50 text-amber-800' };
  if (bmi < 25) return { label: 'Normal', cls: 'bg-teal-50 text-teal-800' };
  if (bmi < 30) return { label: 'Overweight', cls: 'bg-amber-50 text-amber-800' };
  return { label: 'Obesity', cls: 'bg-rose-50 text-rose-800' };
}

function YesNoToggle({
  label,
  help,
  value,
  onChange,
  positiveLabel = 'Yes',
  negativeLabel = 'No',
}: {
  label: string;
  help: string;
  value: number;
  onChange: (next: number) => void;
  positiveLabel?: string;
  negativeLabel?: string;
}) {
  return (
    <div className="flex items-center justify-between gap-3 rounded-lg border border-slate-200 bg-slate-50/60 px-3.5 py-2.5">
      <div className="min-w-0">
        <p className="text-xs font-semibold text-slate-900">{label}</p>
        <p className="mt-0.5 text-[11px] leading-snug text-slate-500">{help}</p>
      </div>
      <div className="inline-flex shrink-0 rounded-md border border-slate-200 bg-white p-0.5 shadow-2xs" role="group" aria-label={label}>
        <button
          type="button"
          onClick={() => onChange(0)}
          className={`rounded px-2.5 py-1 text-xs font-semibold transition ${
            value === 0 ? 'bg-slate-900 text-white' : 'text-slate-600 hover:bg-slate-100'
          }`}
        >
          {negativeLabel}
        </button>
        <button
          type="button"
          onClick={() => onChange(1)}
          className={`rounded px-2.5 py-1 text-xs font-semibold transition ${
            value === 1 ? 'bg-teal-700 text-white' : 'text-slate-600 hover:bg-slate-100'
          }`}
        >
          {positiveLabel}
        </button>
      </div>
    </div>
  );
}

export function PredictionPage() {
  const [values, setValues] = useState<Record<keyof PatientPayload, string>>(defaultPimaValues);
  const [measured, setMeasured] = useState<Record<string, boolean>>({
    Glucose: true,
    BloodPressure: true,
    SkinThickness: true,
    Insulin: true,
    BMI: true,
  });
  const [schemaLoading, setSchemaLoading] = useState(true);
  const [schemaFetchError, setSchemaFetchError] = useState<string | null>(null);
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

  const buildDynamicDefaults = useCallback(
    (s: NonNullable<typeof schema>) => {
      const init: Record<string, string> = {};
      for (const f of s.features) {
        init[f] = String(s.ranges[f]?.median ?? 0);
      }
      return init;
    },
    [],
  );

  const loadSchema = useCallback(() => {
    setSchemaLoading(true);
    setSchemaFetchError(null);
    api
      .getPredictSchema()
      .then((s) => {
        setSchema(s);
        if (s.models.length > 0 && !s.models.includes(modelName)) {
          setModelName(s.models[0]);
        }
        if (!s.is_pima && s.features.length > 0) {
          setDynamicValues(buildDynamicDefaults(s));
        }
      })
      .catch((err) => {
        setSchema(null);
        setSchemaFetchError(err instanceof Error ? err.message : 'Unable to load active model schema.');
      })
      .finally(() => setSchemaLoading(false));
  }, [buildDynamicDefaults, modelName]);

  useEffect(() => {
    loadSchema();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const isBrfssSchema = useMemo(() => {
    if (!schema || schema.is_pima) return false;
    return BRFSS_EXPECTED_FEATURES.every((f) => schema.features.includes(f));
  }, [schema]);

  const handleReset = () => {
    setErrors([]);
    setResult(null);
    setThreshold(0.5);
    if (schema?.is_pima) {
      setValues(defaultPimaValues());
      setMeasured({
        Glucose: true,
        BloodPressure: true,
        SkinThickness: true,
        Insulin: true,
        BMI: true,
      });
    } else if (schema) {
      setDynamicValues(buildDynamicDefaults(schema));
    }
  };

  const handleDynamicSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!schema) return;
    const validationErrors: string[] = [];
    const numericMap: Record<string, number> = {};

    for (const f of schema.features) {
      const raw = (dynamicValues[f] ?? '').trim();
      const num = Number(raw);
      if (raw === '' || !Number.isFinite(num)) {
        validationErrors.push(`${f} must be a valid number.`);
        continue;
      }
      if (isBrfssSchema) {
        if (f === 'BMI' && (num < 10 || num > 100)) {
          validationErrors.push('BMI must be between 10 and 100 kg/m².');
        } else if ((f === 'MentHlth' || f === 'PhysHlth') && (num < 0 || num > 30 || !Number.isInteger(num))) {
          validationErrors.push(`${f} must be a whole number of days between 0 and 30.`);
        } else if (f === 'Age' && (num < 1 || num > 13)) {
          validationErrors.push('Age group must be between 1 (18–24) and 13 (80+).');
        } else if (f === 'Education' && (num < 1 || num > 6)) {
          validationErrors.push('Education level must be between 1 and 6.');
        } else if (f === 'Income' && (num < 1 || num > 8)) {
          validationErrors.push('Income bracket must be between 1 and 8.');
        }
      }
      numericMap[f] = num;
    }

    if (validationErrors.length > 0) {
      setErrors(validationErrors);
      return;
    }

    setSubmitting(true);
    setErrors([]);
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

  const handlePimaSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const validationErrors: string[] = [];
    for (const f of PIMA_FIELD_META) {
      const isMeasured = !f.optional || measured[f.key];
      if (!isMeasured) continue;
      const num = Number(values[f.key]);
      if (values[f.key].trim() === '' || !Number.isFinite(num) || num < f.min || num > f.max) {
        validationErrors.push(`${f.label} must be between ${f.min} and ${f.max} ${f.unit}.`);
      }
    }
    if (validationErrors.length > 0) {
      setErrors(validationErrors);
      return;
    }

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

  const setDynNum = (key: string, val: number) =>
    setDynamicValues((prev) => ({ ...prev, [key]: String(val) }));

  const bmiVal = Number(dynamicValues.BMI ?? 0);
  const bmiMeta = bmiCategory(bmiVal);
  const probPct = result && Number.isFinite(Number(result.probability)) ? Number(result.probability) * 100 : null;
  const riskCategory =
    result == null
      ? null
      : result.prediction === 1
      ? { title: 'Elevated Risk', badge: 'bg-rose-50 text-rose-800 border-rose-200', bar: 'bg-rose-600' }
      : { title: 'Lower Risk', badge: 'bg-teal-50 text-teal-800 border-teal-200', bar: 'bg-teal-600' };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Diabetes Risk Prediction</h1>
          <p className="mt-1 text-sm text-slate-600">
            Model-based educational risk estimation with validated inputs, real trained models, and local feature attribution.
          </p>
        </div>
        {schema?.status === 'ready' && schema.dataset_name && (
          <span className="inline-flex items-center rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-700 shadow-2xs">
            Active Model Schema: <strong className="ml-1 text-slate-900">{schema.dataset_name}</strong>
          </span>
        )}
      </div>

      {schemaLoading ? (
        <LoadingState message="Loading active model schema..." />
      ) : schemaFetchError ? (
        <ErrorState message={schemaFetchError} onRetry={loadSchema} />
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
                className="inline-flex items-center gap-1.5 rounded-md bg-teal-700 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
              >
                {trainingSchema && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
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
      ) : schema && isBrfssSchema ? (
        <form onSubmit={handleDynamicSubmit} className="space-y-6">
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            {/* 1. Health Conditions */}
            <SectionCard
              title="Health Conditions"
              subtitle="Clinical history and cardiovascular indicators (Yes / No)"
              action={<HeartPulse className="h-4.5 w-4.5 text-teal-700" />}
            >
              <div className="space-y-2.5">
                {(['HighBP', 'HighChol', 'CholCheck', 'Stroke', 'HeartDiseaseorAttack', 'DiffWalk'] as const).map(
                  (key) => (
                    <YesNoToggle
                      key={key}
                      label={BRFSS_BINARY_LABELS[key].label}
                      help={BRFSS_BINARY_LABELS[key].help}
                      value={Number(dynamicValues[key] ?? 0)}
                      onChange={(val) => setDynNum(key, val)}
                    />
                  ),
                )}
              </div>
            </SectionCard>

            {/* 2. Lifestyle */}
            <SectionCard
              title="Lifestyle"
              subtitle="Daily habits, physical activity, and dietary factors (Yes / No)"
              action={<Activity className="h-4.5 w-4.5 text-teal-700" />}
            >
              <div className="space-y-2.5">
                {(['Smoker', 'PhysActivity', 'Fruits', 'Veggies', 'HvyAlcoholConsump'] as const).map((key) => (
                  <YesNoToggle
                    key={key}
                    label={BRFSS_BINARY_LABELS[key].label}
                    help={BRFSS_BINARY_LABELS[key].help}
                    value={Number(dynamicValues[key] ?? 0)}
                    onChange={(val) => setDynNum(key, val)}
                  />
                ))}
              </div>
            </SectionCard>

            {/* 3. General Health */}
            <SectionCard
              title="General Health"
              subtitle="Body mass index, self-rated health, and healthcare access"
              action={<ShieldAlert className="h-4.5 w-4.5 text-teal-700" />}
            >
              <div className="space-y-3.5">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                    <div className="flex items-center justify-between gap-2">
                      <label htmlFor="brfss-bmi" className="text-xs font-semibold text-slate-900">
                        BMI <span className="font-normal text-slate-500">(kg/m²)</span>
                      </label>
                      <span className={`rounded px-2 py-0.5 text-[10px] font-semibold ${bmiMeta.cls}`}>
                        {bmiMeta.label}
                      </span>
                    </div>
                    <input
                      id="brfss-bmi"
                      type="number"
                      step="0.1"
                      min={10}
                      max={100}
                      value={dynamicValues.BMI ?? ''}
                      onChange={(e) => setDynamicValues((v) => ({ ...v, BMI: e.target.value }))}
                      className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 focus:border-teal-600 focus:outline-none"
                    />
                    <p className="mt-1 text-[11px] text-slate-500">Valid range: 10 – 100 kg/m²</p>
                  </div>

                  <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                    <label htmlFor="brfss-genhlth" className="block text-xs font-semibold text-slate-900">
                      General Health Rating
                    </label>
                    <select
                      id="brfss-genhlth"
                      value={Number(dynamicValues.GenHlth ?? 3)}
                      onChange={(e) => setDynNum('GenHlth', Number(e.target.value))}
                      className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-900 focus:border-teal-600 focus:outline-none"
                    >
                      {BRFSS_GENHLTH_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>{opt.label}</option>
                      ))}
                    </select>
                    <p className="mt-1 text-[11px] text-slate-500">Self-reported overall health (1–5)</p>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                    <div className="flex items-center justify-between text-xs font-semibold text-slate-900">
                      <label htmlFor="brfss-menthlth">Mental Health (days)</label>
                      <span className="font-mono text-[11px] text-slate-600">{dynamicValues.MentHlth ?? 0} / 30d</span>
                    </div>
                    <input
                      id="brfss-menthlth"
                      type="number"
                      min={0}
                      max={30}
                      step={1}
                      value={dynamicValues.MentHlth ?? '0'}
                      onChange={(e) => setDynamicValues((v) => ({ ...v, MentHlth: e.target.value }))}
                      className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 focus:border-teal-600 focus:outline-none"
                    />
                    <p className="mt-1 text-[11px] text-slate-500">Days mental health not good (0–30)</p>
                  </div>

                  <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                    <div className="flex items-center justify-between text-xs font-semibold text-slate-900">
                      <label htmlFor="brfss-physhlth">Physical Health (days)</label>
                      <span className="font-mono text-[11px] text-slate-600">{dynamicValues.PhysHlth ?? 0} / 30d</span>
                    </div>
                    <input
                      id="brfss-physhlth"
                      type="number"
                      min={0}
                      max={30}
                      step={1}
                      value={dynamicValues.PhysHlth ?? '0'}
                      onChange={(e) => setDynamicValues((v) => ({ ...v, PhysHlth: e.target.value }))}
                      className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 focus:border-teal-600 focus:outline-none"
                    />
                    <p className="mt-1 text-[11px] text-slate-500">Days physical health not good (0–30)</p>
                  </div>
                </div>

                {(['AnyHealthcare', 'NoDocbcCost'] as const).map((key) => (
                  <YesNoToggle
                    key={key}
                    label={BRFSS_BINARY_LABELS[key].label}
                    help={BRFSS_BINARY_LABELS[key].help}
                    value={Number(dynamicValues[key] ?? 0)}
                    onChange={(val) => setDynNum(key, val)}
                  />
                ))}
              </div>
            </SectionCard>

            {/* 4. Demographics */}
            <SectionCard
              title="Demographics"
              subtitle="BRFSS survey demographic categories and socioeconomic brackets"
              action={<UserCheck className="h-4.5 w-4.5 text-teal-700" />}
            >
              <div className="space-y-3.5">
                <YesNoToggle
                  label="Biological Sex"
                  help="CDC BRFSS respondent sex encoding (0 = Female, 1 = Male)"
                  value={Number(dynamicValues.Sex ?? 0)}
                  onChange={(val) => setDynNum('Sex', val)}
                  negativeLabel="Female"
                  positiveLabel="Male"
                />

                <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                  <label htmlFor="brfss-age" className="block text-xs font-semibold text-slate-900">
                    Age Category <span className="font-normal text-slate-500">(BRFSS 1–13)</span>
                  </label>
                  <select
                    id="brfss-age"
                    value={Number(dynamicValues.Age ?? 8)}
                    onChange={(e) => setDynNum('Age', Number(e.target.value))}
                    className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-900 focus:border-teal-600 focus:outline-none"
                  >
                    {BRFSS_AGE_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>{opt.label}</option>
                    ))}
                  </select>
                </div>

                <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                  <label htmlFor="brfss-edu" className="block text-xs font-semibold text-slate-900">
                    Education Level <span className="font-normal text-slate-500">(BRFSS 1–6)</span>
                  </label>
                  <select
                    id="brfss-edu"
                    value={Number(dynamicValues.Education ?? 5)}
                    onChange={(e) => setDynNum('Education', Number(e.target.value))}
                    className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-900 focus:border-teal-600 focus:outline-none"
                  >
                    {BRFSS_EDUCATION_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>{opt.label}</option>
                    ))}
                  </select>
                </div>

                <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                  <label htmlFor="brfss-income" className="block text-xs font-semibold text-slate-900">
                    Annual Household Income <span className="font-normal text-slate-500">(BRFSS 1–8)</span>
                  </label>
                  <select
                    id="brfss-income"
                    value={Number(dynamicValues.Income ?? 6)}
                    onChange={(e) => setDynNum('Income', Number(e.target.value))}
                    className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-900 focus:border-teal-600 focus:outline-none"
                  >
                    {BRFSS_INCOME_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>{opt.label}</option>
                    ))}
                  </select>
                </div>
              </div>
            </SectionCard>
          </div>

          {/* Model Configuration & Actions */}
          <SectionCard
            title="Model Configuration &amp; Prediction"
            subtitle="Select the trained ML model and classification threshold, then run prediction."
          >
            <div className="space-y-4">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <label htmlFor="brfss-model" className="block text-xs font-semibold text-slate-800">
                    Selected ML Model
                  </label>
                  <select
                    id="brfss-model"
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                    className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900 focus:border-teal-600 focus:outline-none"
                  >
                    {schema.models.map((m) => (
                      <option key={m} value={m}>{m}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <div className="flex justify-between text-xs font-semibold text-slate-800">
                    <span>Classification Threshold</span>
                    <span className="font-mono text-teal-800">{threshold.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="mt-3 w-full accent-slate-900"
                  />
                  <div className="mt-1 flex justify-between text-[10px] text-slate-400">
                    <span>0.10 (High sensitivity)</span>
                    <span>0.50</span>
                    <span>0.90 (High specificity)</span>
                  </div>
                </div>
              </div>

              {errors.length > 0 && (
                <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                  <div className="font-semibold">Input Validation / API Error</div>
                  <ul className="mt-1 list-disc pl-4">
                    {errors.map((err, i) => (
                      <li key={i}>{err}</li>
                    ))}
                  </ul>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
                <div className="flex flex-wrap items-center gap-2.5">
                  <button
                    type="submit"
                    disabled={submitting}
                    className="inline-flex items-center gap-2 rounded-md bg-slate-900 px-5 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-slate-800 disabled:opacity-50"
                  >
                    {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                    {submitting ? 'Predicting...' : 'Predict Diabetes Risk'}
                  </button>
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={handleReset}
                    className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Reset Form
                  </button>
                </div>
                <p className="text-[11px] text-slate-500">
                  Educational research estimate only — not clinically validated and not a medical diagnosis.
                </p>
              </div>
            </div>
          </SectionCard>
        </form>
      ) : schema && !schema.is_pima ? (
        <SectionCard
          title={`Input Features (${schema.dataset_name ?? 'Active Model'})`}
          subtitle={`Using the active dataset's ${schema.features.length}-feature schema and trained models.`}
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
                <label className="block text-xs font-semibold text-slate-800">Selected ML Model</label>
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
                <div className="font-semibold">Input Validation / API Error</div>
                <ul className="mt-1 list-disc pl-4">
                  {errors.map((err, i) => (
                    <li key={i}>{err}</li>
                  ))}
                </ul>
              </div>
            )}
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="submit"
                disabled={submitting}
                className="inline-flex items-center gap-2 rounded-md bg-slate-900 px-5 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
              >
                {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {submitting ? 'Predicting...' : 'Predict Diabetes Risk'}
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={handleReset}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset Form
              </button>
            </div>
          </form>
        </SectionCard>
      ) : (
        <SectionCard
          title="Patient Measurement Input"
          subtitle="Defaults correspond to dataset medians. Uncheck optional measurements if unavailable (imputed with training median)."
        >
          <form onSubmit={handlePimaSubmit} className="space-y-5">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              {PIMA_FIELD_META.map((f) => {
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
                <label className="block text-xs font-semibold text-slate-800">Selected ML Model</label>
                <select
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900"
                >
                  {(schema?.models?.length ? schema.models : MODELS).map((m) => (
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

            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="submit"
                disabled={submitting}
                className="inline-flex items-center gap-2 rounded-md bg-slate-900 px-5 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
              >
                {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {submitting ? 'Predicting...' : 'Predict Diabetes Risk'}
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={handleReset}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset Form
              </button>
            </div>
            <p className="text-[11px] text-slate-500">
              Educational estimate only — not clinically validated and not a medical diagnosis.
            </p>
          </form>
        </SectionCard>
      )}

      {result && riskCategory && (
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

          <SectionCard
            title="Prediction Result Summary"
            subtitle={`Computed by ${result.model_name} at classification threshold ${formatFixed(result.threshold, 2)}`}
            action={
              <span className={`rounded-full border px-3 py-1 text-xs font-semibold ${riskCategory.badge}`}>
                {riskCategory.title}
              </span>
            }
          >
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <MetricCard
                label="Risk Category / Group"
                value={result.label}
                sublabel={`${riskCategory.title} (threshold ≥ ${formatFixed(result.threshold, 2)})`}
                accent={result.prediction === 1 ? 'red' : 'teal'}
              />
              <MetricCard
                label="Predicted Probability"
                value={probPct !== null ? `${probPct.toFixed(1)}%` : '—'}
                sublabel={`${result.model_name} (educational score)`}
                accent="navy"
              />
              {result.local_explanation ? (
                <MetricCard
                  label="Baseline (Median Profile)"
                  value={
                    Number.isFinite(Number(result.local_explanation.base_value))
                      ? `${(Number(result.local_explanation.base_value) * 100).toFixed(1)}%`
                      : '—'
                  }
                  sublabel="Score when all inputs are training medians"
                  accent="slate"
                />
              ) : (
                <MetricCard
                  label="Selected ML Model"
                  value={result.model_name}
                  sublabel="Active trained estimator"
                  accent="slate"
                />
              )}
            </div>

            {probPct !== null && (
              <div className="mt-4">
                <div className="mb-1 flex justify-between text-[11px] font-medium text-slate-600">
                  <span>0%</span>
                  <span>Model Score: {probPct.toFixed(1)}%</span>
                  <span>100%</span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className={`h-full rounded-full transition-all ${riskCategory.bar}`}
                    style={{ width: `${Math.min(100, Math.max(2, probPct))}%` }}
                  />
                </div>
              </div>
            )}

            <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50/70 px-3.5 py-2.5 text-[11px] text-amber-900">
              <strong>Medical &amp; Research Disclaimer:</strong> {result.disclaimer}
            </div>
          </SectionCard>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {result.local_explanation && result.local_explanation.contributions?.length > 0 && (
              <SectionCard
                title="Feature Contributions"
                subtitle={result.local_explanation.method}
              >
                <HorizontalAttributionChart
                  data={result.local_explanation.contributions}
                  dataKey="shapley_value"
                  diverging
                  xLabel="Contribution to predicted probability"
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

          {result.dataset_comparison.length > 0 && (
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
          )}
        </div>
      )}
    </div>
  );
}
