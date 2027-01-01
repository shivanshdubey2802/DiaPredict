import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  ErrorBar,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { HistogramBin, ModelMetrics } from '../types/api';
import { formatFixed } from '../utils/format';

const MODEL_COLORS: Record<string, string> = {
  'Logistic Regression': '#1e3a5f',
  'Random Forest': '#0f766e',
  'SVM (RBF)': '#be123c',
};

const NEG_COLOR = '#0f766e';
const POS_COLOR = '#be123c';

export interface ClassDistSlice {
  class_value: number;
  label: string;
  count: number;
  pct: number;
}

export function OutcomePieChart({
  positive,
  negative,
  distribution,
}: {
  positive: number;
  negative: number;
  distribution?: ClassDistSlice[];
}) {
  const total = Math.max(positive + negative, 1);
  const items = distribution && distribution.length === 2
    ? distribution
    : [
        { class_value: 0, label: 'No diabetes (0)', count: negative, pct: Number(((100 * negative) / total).toFixed(1)) },
        { class_value: 1, label: 'Diabetes (1)', count: positive, pct: Number(((100 * positive) / total).toFixed(1)) },
      ];

  const data = items.map((item) => ({
    name: `${item.label}: ${item.count} records (${formatFixed(item.pct, 1)}%)`,
    shortLabel: item.label,
    value: item.count,
    pct: item.pct,
    color: item.class_value === 0 ? NEG_COLOR : POS_COLOR,
  }));

  return (
    <ResponsiveContainer width="100%" height={260}>
      <PieChart>
        <Pie data={data} dataKey="value" nameKey="name" innerRadius={50} outerRadius={80} paddingAngle={2}>
          {data.map((entry) => (
            <Cell key={entry.name} fill={entry.color} />
          ))}
        </Pie>
        <Tooltip formatter={(val: number, _name: string, props: { payload?: { shortLabel?: string; pct?: number } }) => [`${val} records (${formatFixed(props?.payload?.pct, 1, '0.0')}%)`, props?.payload?.shortLabel ?? 'Count']} />
        <Legend verticalAlign="bottom" height={44} wrapperStyle={{ fontSize: '11px' }} />
      </PieChart>
    </ResponsiveContainer>
  );
}

export function OutcomeHistogramChart({ data, xLabel }: { data: HistogramBin[]; xLabel: string }) {
  return (
    <ResponsiveContainer width="100%" height={280}>
      <BarChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 16 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis dataKey="bin_label" tick={{ fontSize: 10 }} interval={3} label={{ value: xLabel, position: 'insideBottom', offset: -10, fontSize: 11 }} />
        <YAxis tick={{ fontSize: 11 }} />
        <Tooltip />
        <Legend verticalAlign="top" height={28} />
        <Bar dataKey="negative" name="No diabetes (0)" stackId="a" fill={NEG_COLOR} fillOpacity={0.8} />
        <Bar dataKey="positive" name="Diabetes (1)" stackId="a" fill={POS_COLOR} fillOpacity={0.85} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function InvalidZeroBarChart({ data }: { data: Array<{ feature: string; zero_count: number; zero_pct: number }> }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis dataKey="feature" tick={{ fontSize: 11 }} />
        <YAxis tick={{ fontSize: 11 }} />
        <Tooltip formatter={(val: number) => [`${val} rows`, 'Zero count']} />
        <Bar dataKey="zero_count" name="Rows with value 0" fill="#1e3a5f" radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function AgeGroupChart({
  data,
}: {
  data: Array<{ 'Age group': string; records: number; positive_rate_pct: number }>;
}) {
  return (
    <ResponsiveContainer width="100%" height={290}>
      <ComposedChart data={data} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis dataKey="Age group" tick={{ fontSize: 11 }} />
        <YAxis yAxisId="left" unit="%" domain={[0, 100]} tick={{ fontSize: 11 }} />
        <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 11 }} />
        <Tooltip />
        <Legend verticalAlign="top" height={28} />
        <Bar yAxisId="left" dataKey="positive_rate_pct" name="Diabetes-positive rate (%)" fill={POS_COLOR} fillOpacity={0.85} radius={[4, 4, 0, 0]} />
        <Line yAxisId="right" type="monotone" dataKey="records" name="Records (n)" stroke="#1e3a5f" strokeWidth={2} dot={{ r: 4 }} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function GlucoseBmiScatterChart({
  data,
}: {
  data: Array<{ glucose: number; bmi: number; outcome: number }>;
}) {
  const neg = data.filter((d) => d.outcome === 0);
  const pos = data.filter((d) => d.outcome === 1);
  return (
    <ResponsiveContainer width="100%" height={300}>
      <ScatterChart margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis type="number" dataKey="glucose" name="Glucose" unit=" mg/dL" tick={{ fontSize: 11 }} />
        <YAxis type="number" dataKey="bmi" name="BMI" unit=" kg/m²" tick={{ fontSize: 11 }} />
        <Tooltip cursor={{ strokeDasharray: '3 3' }} />
        <Legend verticalAlign="top" height={28} />
        <Scatter name="No diabetes (0)" data={neg} fill={NEG_COLOR} fillOpacity={0.55} />
        <Scatter name="Diabetes (1)" data={pos} fill={POS_COLOR} fillOpacity={0.65} />
      </ScatterChart>
    </ResponsiveContainer>
  );
}

export function CorrelationHeatmap({ matrix }: { matrix: Array<Record<string, string | number>> }) {
  if (!matrix.length) return null;
  const cols = Object.keys(matrix[0]).filter((k) => k !== 'feature');

  const cellBg = (v: number) => {
    const abs = Math.min(Math.abs(v), 1);
    if (v >= 0) {
      return `rgba(15, 118, 110, ${(abs * 0.55).toFixed(2)})`;
    }
    return `rgba(190, 18, 60, ${(abs * 0.55).toFixed(2)})`;
  };

  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-xs">
        <thead>
          <tr>
            <th className="border border-slate-200 bg-slate-50 px-2 py-1.5 text-left font-medium text-slate-600">Feature</th>
            {cols.map((c) => (
              <th key={c} className="border border-slate-200 bg-slate-50 px-2 py-1.5 text-center font-medium text-slate-600">
                {c.replace('DiabetesPedigreeFunction', 'DPF').replace('BloodPressure', 'BP').replace('SkinThickness', 'Skin')}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row) => (
            <tr key={String(row.feature)}>
              <td className="border border-slate-200 bg-slate-50 px-2 py-1.5 font-medium text-slate-700">
                {String(row.feature)}
              </td>
              {cols.map((c) => {
                const v = Number(row[c]);
                return (
                  <td
                    key={c}
                    style={{ backgroundColor: cellBg(v) }}
                    className="border border-slate-200 px-2 py-1.5 text-center font-mono text-[11px] text-slate-900"
                  >
                    {formatFixed(v, 2)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ModelComparisonBarChart({ models }: { models: ModelMetrics[] }) {
  const metricKeys: Array<{ key: keyof ModelMetrics; label: string }> = [
    { key: 'accuracy', label: 'Accuracy' },
    { key: 'precision', label: 'Precision' },
    { key: 'recall', label: 'Recall' },
    { key: 'f1', label: 'F1-score' },
    { key: 'roc_auc', label: 'ROC-AUC' },
  ];

  const data = metricKeys.map((m) => {
    const row: Record<string, string | number> = { metric: m.label };
    for (const mod of models) {
      const val = Number(mod[m.key]);
      row[mod.model] = Number.isFinite(val) ? Number(val.toFixed(3)) : 0;
    }
    return row;
  });

  return (
    <ResponsiveContainer width="100%" height={290}>
      <BarChart data={data} margin={{ top: 10, right: 12, left: 0, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis dataKey="metric" tick={{ fontSize: 11 }} />
        <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
        <Tooltip />
        <Legend verticalAlign="top" height={28} />
        {models.map((mod) => (
          <Bar key={mod.model} dataKey={mod.model} fill={MODEL_COLORS[mod.model] || '#334155'} radius={[3, 3, 0, 0]} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

export function RocCurveChart({
  rocCurves,
}: {
  rocCurves: Record<string, { auc: number; points: Array<{ fpr: number; tpr: number }> }>;
}) {
  // Build unified dataset or render multiple Lines via Scatter/Line
  const series = Object.entries(rocCurves);
  return (
    <ResponsiveContainer width="100%" height={290}>
      <LineChart margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis
          type="number"
          dataKey="fpr"
          domain={[0, 1]}
          tick={{ fontSize: 11 }}
          label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -10, fontSize: 11 }}
        />
        <YAxis
          type="number"
          dataKey="tpr"
          domain={[0, 1]}
          tick={{ fontSize: 11 }}
          label={{ value: 'True Positive Rate', angle: -90, position: 'insideLeft', fontSize: 11 }}
        />
        <Tooltip formatter={(val: number) => formatFixed(val, 3)} />
        <Legend verticalAlign="top" height={28} />
        <Line
          data={[{ fpr: 0, tpr: 0 }, { fpr: 1, tpr: 1 }]}
          dataKey="tpr"
          name="Chance (0.500)"
          stroke="#94a3b8"
          strokeDasharray="4 4"
          dot={false}
        />
        {series.map(([name, info]) => (
          <Line
            key={name}
            data={info.points}
            dataKey="tpr"
            name={`${name} (${formatFixed(info?.auc, 3)})`}
            stroke={MODEL_COLORS[name] || '#334155'}
            strokeWidth={2}
            dot={false}
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

export function CalibrationCurveChart({
  calibration,
}: {
  calibration: Record<string, { brier_score: number; bins: Array<{ mean_predicted: number; fraction_positive: number }> }>;
}) {
  return (
    <ResponsiveContainer width="100%" height={290}>
      <LineChart margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis
          type="number"
          dataKey="mean_predicted"
          domain={[0, 1]}
          tick={{ fontSize: 11 }}
          label={{ value: 'Mean Predicted Probability', position: 'insideBottom', offset: -10, fontSize: 11 }}
        />
        <YAxis
          type="number"
          dataKey="fraction_positive"
          domain={[0, 1]}
          tick={{ fontSize: 11 }}
          label={{ value: 'Observed Positive Fraction', angle: -90, position: 'insideLeft', fontSize: 11 }}
        />
        <Tooltip formatter={(val: number) => formatFixed(val, 3)} />
        <Legend verticalAlign="top" height={28} />
        <Line
          data={[{ mean_predicted: 0, fraction_positive: 0 }, { mean_predicted: 1, fraction_positive: 1 }]}
          dataKey="fraction_positive"
          name="Perfect calibration"
          stroke="#94a3b8"
          strokeDasharray="4 4"
          dot={false}
        />
        {Object.entries(calibration ?? {}).map(([name, info]) => (
          <Line
            key={name}
            data={info.bins}
            dataKey="fraction_positive"
            name={`${name} (Brier ${formatFixed(info?.brier_score, 3)})`}
            stroke={MODEL_COLORS[name] || '#334155'}
            strokeWidth={2}
            dot={{ r: 3.5 }}
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

export function ConfusionMatrixGrid({ metrics }: { metrics: ModelMetrics }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-3">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-xs font-semibold text-slate-900">{metrics.model}</span>
        <span className="font-mono text-[11px] text-slate-500">thr={formatFixed(metrics.threshold, 2)}</span>
      </div>
      <div className="grid grid-cols-2 gap-1.5 text-center text-xs">
        <div className="rounded bg-teal-50 p-2.5 border border-teal-200">
          <div className="text-[10px] font-medium text-teal-800 uppercase">TN (Correct Neg)</div>
          <div className="mt-0.5 text-lg font-bold text-teal-900">{metrics.tn}</div>
        </div>
        <div className="rounded bg-rose-50/70 p-2.5 border border-rose-200">
          <div className="text-[10px] font-medium text-rose-800 uppercase">FP (False Alarm)</div>
          <div className="mt-0.5 text-lg font-bold text-rose-900">{metrics.fp}</div>
        </div>
        <div className="rounded bg-amber-50 p-2.5 border border-amber-200">
          <div className="text-[10px] font-medium text-amber-800 uppercase">FN (Missed Pos)</div>
          <div className="mt-0.5 text-lg font-bold text-amber-900">{metrics.fn}</div>
        </div>
        <div className="rounded bg-slate-100 p-2.5 border border-slate-300">
          <div className="text-[10px] font-medium text-slate-700 uppercase">TP (Correct Pos)</div>
          <div className="mt-0.5 text-lg font-bold text-slate-900">{metrics.tp}</div>
        </div>
      </div>
    </div>
  );
}

export function HorizontalAttributionChart({
  data,
  dataKey,
  nameKey = 'feature',
  errorKey,
  diverging = false,
  xLabel = 'Contribution',
}: {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  data: Array<Record<string, any>>;
  dataKey: string;
  nameKey?: string;
  errorKey?: string;
  diverging?: boolean;
  xLabel?: string;
}) {
  return (
    <ResponsiveContainer width="100%" height={280}>
      <BarChart data={data} layout="vertical" margin={{ top: 8, right: 24, left: 60, bottom: 16 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis
          type="number"
          tick={{ fontSize: 11 }}
          label={{ value: xLabel, position: 'insideBottom', offset: -10, fontSize: 11 }}
        />
        <YAxis type="category" dataKey={nameKey} tick={{ fontSize: 11 }} width={110} />
        <Tooltip formatter={(v: number) => formatFixed(v, 4)} />
        {diverging && <ReferenceLine x={0} stroke="#64748b" />}
        <Bar dataKey={dataKey} radius={[0, 3, 3, 0]}>
          {errorKey && <ErrorBar dataKey={errorKey} direction="x" width={4} strokeWidth={1.5} stroke="#475569" />}
          {data.map((entry, idx) => {
            const val = Number(entry[dataKey] ?? 0);
            const fill = diverging ? (val >= 0 ? POS_COLOR : NEG_COLOR) : '#1e3a5f';
            return <Cell key={idx} fill={fill} />;
          })}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function WhatIfLineChart({
  points,
  feature,
  unit,
  currentValue,
}: {
  points: Array<{ x: number; probability: number }>;
  feature: string;
  unit: string;
  currentValue: number | null;
}) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart data={points} margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis
          type="number"
          dataKey="x"
          domain={['auto', 'auto']}
          tick={{ fontSize: 11 }}
          label={{ value: `${feature} (${unit})`, position: 'insideBottom', offset: -10, fontSize: 11 }}
        />
        <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'Model Score', angle: -90, position: 'insideLeft', fontSize: 11 }} />
        <Tooltip formatter={(v: number) => formatFixed(v, 3)} />
        {currentValue !== null && (
          <ReferenceLine x={currentValue} stroke={POS_COLOR} strokeDasharray="4 4" label={{ value: 'Current', position: 'top', fontSize: 10, fill: POS_COLOR }} />
        )}
        <Line type="monotone" dataKey="probability" stroke="#1e3a5f" strokeWidth={2.2} dot={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}
