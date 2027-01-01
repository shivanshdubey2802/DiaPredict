import { useMemo, useState } from 'react';
import { Download, RefreshCw } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { ErrorState, LoadingState, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';
import { formatFixed } from '../utils/format';

export function EfficiencyLabPage() {
  const [warmupRuns, setWarmupRuns] = useState(5);
  const [singleRuns, setSingleRuns] = useState(40);
  const [batchRuns, setBatchRuns] = useState(20);
  const [refreshTick, setRefreshTick] = useState(0);

  const queryParams = useMemo(
    () => ({ refresh: refreshTick > 0, warmupRuns, singleRuns, batchRuns }),
    [refreshTick, warmupRuns, singleRuns, batchRuns],
  );

  const { data, loading, error, reload } = useAsync(
    (signal) => api.getEfficiency(queryParams, signal),
    [queryParams],
  );

  if (loading && !data) return <LoadingState message="Running repeatable inference benchmarks..." />;
  if (error || !data) return <ErrorState message={error || 'Failed to run efficiency benchmarks'} onRetry={reload} />;

  const fastest = [...data.models].sort((a, b) => a.single_latency_median_ms - b.single_latency_median_ms)[0];
  const topAuc = [...data.models].sort((a, b) => b.test_roc_auc - a.test_roc_auc)[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Model Efficiency Lab</h1>
          <p className="mt-1 text-sm text-slate-600">
            Measured component artifact sizes, warm-up controlled latencies (median, mean, SD, p95), throughput, and memory.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setRefreshTick((n) => n + 1)}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Re-run Benchmark
          </button>
          <a
            href={api.efficiencyExportUrl('csv', { warmupRuns, singleRuns, batchRuns })}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV
          </a>
          <a
            href={api.efficiencyExportUrl('json', { warmupRuns, singleRuns, batchRuns })}
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
          >
            <Download className="h-3.5 w-3.5" />
            Export JSON
          </a>
        </div>
      </div>

      <div className="rounded-lg border border-slate-200 bg-slate-100/70 px-4 py-2.5 text-xs text-slate-700 space-y-1">
        <div>
          <strong>Environment:</strong> {data.environment.os} · CPU: {data.environment.processor} (
          {data.environment.cpu_count ?? '?'} cores) · Python {data.environment.python} · scikit-learn{' '}
          {data.environment.scikit_learn} · Threads (OMP/BLAS): {data.environment.omp_num_threads ?? 'default'}/
          {data.environment.openblas_num_threads ?? 'default'}.
        </div>
        <div>
          <strong>Methodology &amp; Energy Notice:</strong> {data.measurement_note} Energy consumption:{' '}
          <span className="font-mono font-semibold">{data.energy_consumption ?? 'unavailable'}</span>.
        </div>
        {data.benchmark_timestamp_utc && (
          <div className="font-mono text-[11px] text-slate-500">
            Benchmark Timestamp: {data.benchmark_timestamp_utc} · Warm-up: {data.warmup_runs ?? 5} · Single runs: {data.single_runs} · Batch runs: {data.batch_runs} (n={data.batch_size})
          </div>
        )}
      </div>

      <SectionCard
        title="Reproducible Benchmark Configuration"
        subtitle="All models are evaluated sequentially under identical inputs and thread settings"
      >
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3 text-xs">
          <div>
            <label className="block font-semibold text-slate-700">Warm-up Runs</label>
            <select
              value={warmupRuns}
              onChange={(e) => setWarmupRuns(Number(e.target.value))}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-medium"
            >
              <option value={3}>3 warm-up runs</option>
              <option value={5}>5 warm-up runs</option>
              <option value={10}>10 warm-up runs</option>
            </select>
          </div>
          <div>
            <label className="block font-semibold text-slate-700">Single-Sample Repeats</label>
            <select
              value={singleRuns}
              onChange={(e) => setSingleRuns(Number(e.target.value))}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-medium"
            >
              <option value={20}>20 runs</option>
              <option value={40}>40 runs</option>
              <option value={80}>80 runs</option>
            </select>
          </div>
          <div>
            <label className="block font-semibold text-slate-700">Batch Repeats (n={data.batch_size})</label>
            <select
              value={batchRuns}
              onChange={(e) => setBatchRuns(Number(e.target.value))}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-medium"
            >
              <option value={10}>10 runs</option>
              <option value={20}>20 runs</option>
              <option value={40}>40 runs</option>
            </select>
          </div>
        </div>
      </SectionCard>

      <SectionCard
        title="Latency, Throughput &amp; Memory Summary"
        subtitle={`Measured across ${data.single_runs} single-sample runs and ${data.batch_runs} batch runs (n=${data.batch_size})`}
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Model</th>
                <th className="px-2 py-2 font-medium">Single Med / Mean / p95 (ms)</th>
                <th className="px-2 py-2 font-medium">Single Prep vs Est (ms)</th>
                <th className="px-2 py-2 font-medium">Batch Med / p95 (ms)</th>
                <th className="px-2 py-2 font-medium">Throughput (/s)</th>
                <th className="px-2 py-2 font-medium">Traced Python (KB)</th>
                <th className="px-2 py-2 font-medium">Process RSS (MB)</th>
                <th className="pl-2 py-2 font-medium">Test AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.models.map((m) => (
                <tr key={m.model}>
                  <td className="py-2.5 pr-3 font-medium text-slate-900">{m.model}</td>
                  <td className="px-2 py-2.5 font-mono">
                    {formatFixed(m.single_latency_median_ms, 2)} / {formatFixed(m.single_latency_mean_ms ?? m.single_latency_median_ms, 2)} / {formatFixed(m.single_latency_p95_ms ?? m.single_latency_median_ms, 2)}
                    <span className="block text-[10px] text-slate-400">± {formatFixed(m.single_latency_std_ms, 2)} SD</span>
                  </td>
                  <td className="px-2 py-2.5 font-mono">
                    {formatFixed(m.single_preprocess_median_ms ?? 0, 2)} / {formatFixed(m.single_estimator_median_ms ?? 0, 2)}
                  </td>
                  <td className="px-2 py-2.5 font-mono">
                    {formatFixed(m.batch_latency_median_ms, 2)} / {formatFixed(m.batch_latency_p95_ms ?? m.batch_latency_median_ms, 2)}
                  </td>
                  <td className="px-2 py-2.5 font-mono font-semibold text-teal-800">
                    {m.throughput_samples_per_sec?.toLocaleString() ?? '—'}
                  </td>
                  <td className="px-2 py-2.5 font-mono">{formatFixed(m.peak_traced_memory_kb, 1)}</td>
                  <td className="px-2 py-2.5 font-mono">{formatFixed(m.process_rss_mb ?? 0, 1)}</td>
                  <td className="pl-2 py-2.5 font-mono">{formatFixed(m.test_roc_auc, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="Performance vs. Single-Sample Latency"
          subtitle="ROC-AUC vs. median single-sample inference latency (ms); bubble size reflects full pipeline KiB"
        >
          <ResponsiveContainer width="100%" height={270}>
            <ScatterChart margin={{ top: 12, right: 20, left: 0, bottom: 16 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                type="number"
                dataKey="single_latency_median_ms"
                name="Latency (ms)"
                tick={{ fontSize: 11 }}
                label={{ value: 'Single-sample latency (ms)', position: 'insideBottom', offset: -10, fontSize: 11 }}
              />
              <YAxis
                type="number"
                dataKey="test_roc_auc"
                name="ROC-AUC"
                domain={[0.75, 0.85]}
                tick={{ fontSize: 11 }}
                label={{ value: 'Test ROC-AUC', angle: -90, position: 'insideLeft', fontSize: 11 }}
              />
              <ZAxis type="number" dataKey="serialized_size_kb" range={[80, 450]} name="Pipeline Size (KiB)" />
              <Tooltip
                cursor={{ strokeDasharray: '3 3' }}
                formatter={(val: number, name: string) => [val, name]}
                labelFormatter={(_, payload) => payload?.[0]?.payload?.model ?? ''}
              />
              <Scatter data={data.models} fill="#1e3a5f" />
            </ScatterChart>
          </ResponsiveContainer>
        </SectionCard>

        <SectionCard
          title="Artifact Size Breakdown (KiB)"
          subtitle="Full pipeline (.joblib) vs. Preprocessing ColumnTransformer vs. Estimator-only"
        >
          <ResponsiveContainer width="100%" height={270}>
            <BarChart data={data.models} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="model" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend verticalAlign="top" height={28} />
              <Bar dataKey="serialized_size_kb" name="Full Pipeline (KiB)" fill="#1e3a5f" radius={[3, 3, 0, 0]} />
              <Bar dataKey="estimator_only_size_kb" name="Estimator Only (KiB)" fill="#0f766e" radius={[3, 3, 0, 0]} />
              <Bar dataKey="preprocessor_size_kb" name="Preprocessor (KiB)" fill="#94a3b8" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </SectionCard>
      </div>

      <SectionCard title="Accuracy vs. Computational Cost Summary" subtitle="Computed directly from current benchmark run">
        <p className="text-xs leading-relaxed text-slate-700">
          In this benchmark run, <strong>{fastest.model}</strong> achieved the lowest median single-sample latency (
          <span className="font-mono">{formatFixed(fastest.single_latency_median_ms, 2)} ms</span>, full pipeline{' '}
          <span className="font-mono">{formatFixed(fastest.serialized_size_kb, 2)} KiB</span>), while{' '}
          <strong>{topAuc.model}</strong> achieved the highest held-out ROC-AUC (
          <span className="font-mono">{formatFixed(topAuc.test_roc_auc, 3)}</span>, single-sample median{' '}
          <span className="font-mono">{formatFixed(topAuc.single_latency_median_ms, 2)} ms</span>). Note that Python{' '}
          <code className="rounded bg-slate-100 px-1">tracemalloc</code> reflects Python-heap allocations during inference,
          whereas <code className="rounded bg-slate-100 px-1">Process RSS</code> reflects OS-level resident memory.
        </p>
      </SectionCard>
    </div>
  );
}
