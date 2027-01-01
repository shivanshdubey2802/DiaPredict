import { useMemo, useState } from 'react';
import { Download } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ErrorState, LoadingState, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';
import { formatFixed, formatMeanStd } from '../utils/format';

const PALETTE = ['#1e3a5f', '#0f766e', '#be123c', '#7c3aed'];

const NOISE_PRESETS = [
  { label: 'Standard (0.0 – 0.50)', value: '0.0,0.05,0.10,0.20,0.35,0.50' },
  { label: 'High Stress (0.0 – 1.00)', value: '0.0,0.10,0.25,0.50,0.75,1.00' },
];

const MISSING_PRESETS = [
  { label: 'Standard (0% – 50%)', value: '0.0,0.10,0.20,0.30,0.50' },
  { label: 'Heavy (0% – 70%)', value: '0.0,0.15,0.30,0.50,0.70' },
];

export function RobustnessLabPage() {
  const [threshold, setThreshold] = useState(0.5);
  const [nSeeds, setNSeeds] = useState(5);
  const [noiseLevels, setNoiseLevels] = useState(NOISE_PRESETS[0].value);
  const [missingRates, setMissingRates] = useState(MISSING_PRESETS[0].value);
  const [metric, setMetric] = useState<'roc_auc' | 'f1' | 'accuracy' | 'recall' | 'prediction_stability'>('roc_auc');

  const queryParams = useMemo(
    () => ({ threshold, nSeeds, noiseLevels, missingRates }),
    [threshold, nSeeds, noiseLevels, missingRates],
  );

  const { data, loading, error, reload } = useAsync(
    (signal) => api.getRobustness(queryParams, signal),
    [queryParams],
  );

  if (loading && !data) return <LoadingState message="Running multi-seed simulated robustness tests..." />;
  if (error || !data) return <ErrorState message={error || 'Failed to load robustness lab'} onRetry={reload} />;

  const modelNames = Object.keys(data.baseline ?? {});
  const colorFor = (name: string, idx: number) => PALETTE[idx % PALETTE.length];

  const noiseChartData = data.noise.levels.map((lvl) => {
    const row: Record<string, number> = { level: lvl.noise_level };
    for (const m of modelNames) {
      const val = Number(lvl.models?.[m]?.[metric]);
      if (Number.isFinite(val)) row[m] = Number(val.toFixed(4));
    }
    return row;
  });

  const missingChartData = data.missingness.levels.map((lvl) => {
    const row: Record<string, number> = { level: Math.round(lvl.missing_rate * 100) };
    for (const m of modelNames) {
      const val = Number(lvl.models?.[m]?.[metric]);
      if (Number.isFinite(val)) row[m] = Number(val.toFixed(4));
    }
    return row;
  });

  const fmtStat = (mean: number, sd?: number) =>
    sd !== undefined && nSeeds > 1 ? formatMeanStd(mean, sd, 3) : formatFixed(mean, 3);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Robustness Lab</h1>
          <p className="mt-1 text-sm text-slate-600">
            Reproducible multi-seed simulated stress testing on copies of the held-out test split (never modifying original data).
          </p>
        </div>
        <div className="flex items-center gap-2">
          <a
            href={api.robustnessExportUrl('csv', queryParams)}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV
          </a>
          <a
            href={api.robustnessExportUrl('json', queryParams)}
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
          >
            <Download className="h-3.5 w-3.5" />
            Export JSON
          </a>
        </div>
      </div>

      <SectionCard
        title="Experiment Configuration &amp; Reproducibility Provenance"
        subtitle="Adjust perturbation levels, random seeds, and decision threshold"
      >
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4 text-xs">
          <div>
            <label className="block font-semibold text-slate-700">Plotted Metric</label>
            <select
              value={metric}
              onChange={(e) => setMetric(e.target.value as typeof metric)}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-800"
            >
              <option value="roc_auc">ROC-AUC</option>
              <option value="f1">F1-score</option>
              <option value="accuracy">Accuracy</option>
              <option value="recall">Recall</option>
              <option value="prediction_stability">Prediction Stability</option>
            </select>
          </div>
          <div>
            <label className="block font-semibold text-slate-700">Repeated Seeds ({nSeeds})</label>
            <select
              value={nSeeds}
              onChange={(e) => setNSeeds(Number(e.target.value))}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-800"
            >
              <option value={1}>1 seed (42)</option>
              <option value={3}>3 seeds (42–44)</option>
              <option value={5}>5 seeds (42–46)</option>
              <option value={10}>10 seeds (42–51)</option>
            </select>
          </div>
          <div>
            <label className="block font-semibold text-slate-700">Gaussian Noise Levels (σ)</label>
            <select
              value={noiseLevels}
              onChange={(e) => setNoiseLevels(e.target.value)}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-800"
            >
              {NOISE_PRESETS.map((p) => (
                <option key={p.value} value={p.value}>{p.label}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="block font-semibold text-slate-700">Missingness Rates</label>
            <select
              value={missingRates}
              onChange={(e) => setMissingRates(e.target.value)}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-800"
            >
              {MISSING_PRESETS.map((p) => (
                <option key={p.value} value={p.value}>{p.label}</option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-4 border-t border-slate-100 pt-3 text-xs">
          <div className="flex items-center gap-3">
            <span className="font-semibold text-slate-700">Decision Threshold: {threshold.toFixed(2)}</span>
            <input
              type="range"
              min={0.2}
              max={0.8}
              step={0.05}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-32 accent-slate-900"
            />
          </div>
          {data.metadata && (
            <div className="flex flex-wrap gap-3 font-mono text-[11px] text-slate-500">
              <span>Train/Test: {data.metadata.n_train}/{data.metadata.n_test}</span>
              <span>Model: {data.metadata.model_version}</span>
              <span>SHA-256: {data.metadata.dataset_sha256.slice(0, 12)}...</span>
            </div>
          )}
        </div>
      </SectionCard>

      {data.baseline && (
        <SectionCard
          title="Unperturbed Held-Out Baseline Reference"
          subtitle={`Original test split (n=${data.metadata?.n_test ?? 154}) at threshold=${threshold.toFixed(2)}`}
        >
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
            {modelNames.map((name) => {
              const b = data.baseline![name];
              return (
                <div key={name} className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <div className="font-semibold text-slate-900">{name}</div>
                  <div className="mt-1 font-mono text-[11px] text-slate-600">
                    AUC {formatFixed(b?.roc_auc, 3)} · Acc {formatFixed(b?.accuracy, 3)} · Rec {formatFixed(b?.recall, 3)} · F1 {formatFixed(b?.f1, 3)}
                  </div>
                </div>
              );
            })}
          </div>
        </SectionCard>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="Gaussian Noise Sensitivity (Simulated)"
          subtitle={`Mean ${metric} across ${nSeeds} seed(s)`}
        >
          <ResponsiveContainer width="100%" height={270}>
            <LineChart data={noiseChartData} margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="level" tick={{ fontSize: 11 }} label={{ value: 'Noise σ (× train std)', position: 'insideBottom', offset: -10, fontSize: 11 }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend verticalAlign="top" height={28} />
              {modelNames.map((m, i) => (
                <Line key={m} type="monotone" dataKey={m} stroke={colorFor(m, i)} strokeWidth={2} dot={{ r: 3.5 }} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </SectionCard>

        <SectionCard
          title="Missing-Value Sensitivity (Simulated)"
          subtitle={`Mean ${metric} across ${nSeeds} seed(s) using trained pipeline median imputation`}
        >
          <ResponsiveContainer width="100%" height={270}>
            <LineChart data={missingChartData} margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="level" unit="%" tick={{ fontSize: 11 }} label={{ value: 'Masked Missingness (%)', position: 'insideBottom', offset: -10, fontSize: 11 }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend verticalAlign="top" height={28} />
              {modelNames.map((m, i) => (
                <Line key={m} type="monotone" dataKey={m} stroke={colorFor(m, i)} strokeWidth={2} dot={{ r: 3.5 }} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </SectionCard>
      </div>

      <SectionCard
        title="Noise Perturbation Metrics Table (Simulated, Mean ± SD)"
        subtitle={`Aggregated across ${nSeeds} seed(s); n=${data.metadata?.n_test ?? 154} held-out test samples`}
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Noise σ</th>
                <th className="px-2 py-2 font-medium">Model</th>
                <th className="px-2 py-2 font-medium">Accuracy</th>
                <th className="px-2 py-2 font-medium">Precision</th>
                <th className="px-2 py-2 font-medium">Recall</th>
                <th className="px-2 py-2 font-medium">F1</th>
                <th className="px-2 py-2 font-medium">ROC-AUC</th>
                <th className="pl-2 py-2 font-medium">Stability</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.noise.levels.flatMap((lvl) =>
                modelNames.map((name) => {
                  const m = lvl.models[name];
                  if (!m) return null;
                  return (
                    <tr key={`${lvl.noise_level}-${name}`}>
                      <td className="py-1.5 pr-3 font-mono">{lvl.noise_level.toFixed(2)}</td>
                      <td className="px-2 py-1.5 font-medium text-slate-900">{name}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtStat(m.accuracy, m.std?.accuracy)}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtStat(m.precision, m.std?.precision)}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtStat(m.recall, m.std?.recall)}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtStat(m.f1, m.std?.f1)}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtStat(m.roc_auc, m.std?.roc_auc)}</td>
                      <td className="pl-2 py-1.5 font-mono font-semibold text-teal-800">
                        {fmtStat(m.prediction_stability, m.std?.prediction_stability)}
                      </td>
                    </tr>
                  );
                }),
              )}
            </tbody>
          </table>
        </div>
      </SectionCard>

      <SectionCard
        title="Missing-Value Sensitivity Table (Simulated, Mean ± SD)"
        subtitle={data.missingness.protocol}
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Missing Rate</th>
                <th className="px-2 py-2 font-medium">Model</th>
                <th className="px-2 py-2 font-medium">Accuracy</th>
                <th className="px-2 py-2 font-medium">Precision</th>
                <th className="px-2 py-2 font-medium">Recall</th>
                <th className="px-2 py-2 font-medium">F1</th>
                <th className="px-2 py-2 font-medium">ROC-AUC</th>
                <th className="pl-2 py-2 font-medium">Stability</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.missingness.levels.flatMap((lvl) =>
                modelNames.map((name) => {
                  const m = lvl.models[name];
                  if (!m) return null;
                  return (
                    <tr key={`${lvl.missing_rate}-${name}`}>
                      <td className="py-1.5 pr-3 font-mono">{Math.round(lvl.missing_rate * 100)}%</td>
                      <td className="px-2 py-1.5 font-medium text-slate-900">{name}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtStat(m.accuracy, m.std?.accuracy)}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtStat(m.precision, m.std?.precision)}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtStat(m.recall, m.std?.recall)}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtStat(m.f1, m.std?.f1)}</td>
                      <td className="px-2 py-1.5 font-mono">{fmtStat(m.roc_auc, m.std?.roc_auc)}</td>
                      <td className="pl-2 py-1.5 font-mono font-semibold text-teal-800">
                        {fmtStat(m.prediction_stability, m.std?.prediction_stability)}
                      </td>
                    </tr>
                  );
                }),
              )}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
}
