import { useMemo, useState } from 'react';
import { Download, Upload } from 'lucide-react';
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
import { ErrorState, LoadingState, MetricCard, SectionCard } from '../components/UI';
import { useAsync } from '../hooks/useAsync';
import { api } from '../services/api';
import type { DriftResponse } from '../types/api';
import { formatFixed, formatMeanStd } from '../utils/format';

function downloadBlob(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function DataDriftPage() {
  const [referencePreset, setReferencePreset] = useState<'train' | 'full'>('train');
  const [psiModerate, setPsiModerate] = useState(0.1);
  const [psiSignificant, setPsiSignificant] = useState(0.25);
  const [ksAlpha, setKsAlpha] = useState(0.05);

  const driftParams = useMemo(
    () => ({ referencePreset, psiModerate, psiSignificant, ksAlpha }),
    [referencePreset, psiModerate, psiSignificant, ksAlpha],
  );

  const baselineQuery = useAsync(
    (signal) => api.getBaselineDrift(driftParams, signal),
    [driftParams],
  );

  const [customResult, setCustomResult] = useState<DriftResponse | null>(null);
  const [compFile, setCompFile] = useState<File | null>(null);
  const [refFile, setRefFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [selectedFeature, setSelectedFeature] = useState('Glucose');

  const activeData = customResult || baselineQuery.data;
  const featureOptions = activeData ? activeData.features.map((f) => f.feature) : [];
  const activeSelectedFeature = featureOptions.includes(selectedFeature)
    ? selectedFeature
    : (featureOptions[0] ?? 'Glucose');

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!compFile) return;
    if (psiModerate >= psiSignificant) {
      setUploadError('PSI moderate threshold must be strictly less than PSI significant threshold.');
      return;
    }
    setUploading(true);
    setUploadError(null);
    try {
      const res = await api.analyzeDrift(compFile, refFile, driftParams);
      setCustomResult(res);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Drift analysis failed');
    } finally {
      setUploading(false);
    }
  };

  const handleExport = (format: 'csv' | 'json') => {
    if (!activeData) return;
    if (!customResult) {
      window.location.href = api.driftExportUrl(format, driftParams);
      return;
    }
    if (format === 'json') {
      downloadBlob(JSON.stringify(activeData, null, 2), 'diapredict_drift_report.json', 'application/json');
      return;
    }
    const lines = [
      'DiaPredict Covariate Drift Report',
      `Analyzed UTC,${activeData.analyzed_at_utc ?? ''}`,
      `Reference,${activeData.reference_name},rows=${activeData.reference_rows},sha256=${activeData.reference_sha256 ?? ''}`,
      `Comparison,${activeData.comparison_name},rows=${activeData.comparison_rows},sha256=${activeData.comparison_sha256 ?? ''}`,
      `Thresholds,psi_moderate=${psiModerate},psi_significant=${psiSignificant},ks_alpha=${ksAlpha}`,
      '',
      'Feature,Ref Valid N,Ref Excluded,Comp Valid N,Comp Excluded,Ref Mean,Ref SD,Comp Mean,Comp SD,PSI,PSI Status,KS Stat,KS p-value,KS Significant',
      ...activeData.features.map((f) =>
        [
          f.feature, f.ref_n, f.ref_excluded ?? 0, f.cur_n, f.cur_excluded ?? 0,
          f.ref_mean ?? '', f.ref_std ?? '', f.cur_mean ?? '', f.cur_std ?? '',
          f.psi ?? '', f.psi_status, f.ks_statistic ?? '', f.ks_pvalue ?? '', f.ks_significant,
        ].join(','),
      ),
    ];
    downloadBlob(lines.join('\n'), 'diapredict_drift_report.csv', 'text/csv');
  };

  if (baselineQuery.loading && !activeData) return <LoadingState message="Computing covariate drift..." />;
  if (baselineQuery.error && !activeData) {
    return <ErrorState message={baselineQuery.error} onRetry={baselineQuery.reload} />;
  }
  if (!activeData) return null;

  const statusBadge = (status: string) => {
    if (status === 'significant_drift') return 'bg-rose-50 text-rose-800 border-rose-200';
    if (status === 'moderate_drift') return 'bg-amber-50 text-amber-800 border-amber-200';
    if (status === 'no_significant_drift') return 'bg-teal-50 text-teal-800 border-teal-200';
    return 'bg-slate-100 text-slate-700 border-slate-300';
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Data Drift Lab</h1>
          <p className="mt-1 text-sm text-slate-600">
            Schema-validated covariate drift monitoring using Population Stability Index (PSI) and two-sample KS tests.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => handleExport('csv')}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV
          </button>
          <button
            type="button"
            onClick={() => handleExport('json')}
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
          >
            <Download className="h-3.5 w-3.5" />
            Export JSON
          </button>
        </div>
      </div>

      <SectionCard
        title="Dataset Selection &amp; Configurable Drift Thresholds"
        subtitle="Reference dataset remains unchanged. Uploaded CSVs are schema-validated for all 8 numeric features."
      >
        <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4 text-xs">
          <div>
            <label className="block font-semibold text-slate-700">Default Reference Cohort</label>
            <select
              value={referencePreset}
              onChange={(e) => setReferencePreset(e.target.value as 'train' | 'full')}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-medium"
            >
              <option value="train">Training Split (n=614)</option>
              <option value="full">Full Pima Dataset (n=768)</option>
            </select>
          </div>
          <div>
            <label className="block font-semibold text-slate-700">PSI Moderate Threshold</label>
            <input
              type="number"
              step={0.05}
              min={0.01}
              max={0.5}
              value={psiModerate}
              onChange={(e) => setPsiModerate(Number(e.target.value))}
              className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 font-mono"
            />
          </div>
          <div>
            <label className="block font-semibold text-slate-700">PSI Significant Threshold</label>
            <input
              type="number"
              step={0.05}
              min={0.05}
              max={1.0}
              value={psiSignificant}
              onChange={(e) => setPsiSignificant(Number(e.target.value))}
              className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 font-mono"
            />
          </div>
          <div>
            <label className="block font-semibold text-slate-700">KS Significance (α)</label>
            <select
              value={ksAlpha}
              onChange={(e) => setKsAlpha(Number(e.target.value))}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono"
            >
              <option value={0.01}>0.01</option>
              <option value={0.05}>0.05</option>
              <option value={0.1}>0.10</option>
            </select>
          </div>
        </div>

        <form onSubmit={handleAnalyze} className="flex flex-wrap items-end gap-4 border-t border-slate-100 pt-4 text-xs">
          <div>
            <label className="block font-semibold text-slate-700">Comparison CSV (Required)</label>
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setCompFile(e.target.files?.[0] ?? null)}
              className="mt-1 block text-xs text-slate-600"
            />
          </div>
          <div>
            <label className="block font-semibold text-slate-700">Custom Reference CSV (Optional)</label>
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setRefFile(e.target.files?.[0] ?? null)}
              className="mt-1 block text-xs text-slate-600"
            />
          </div>
          <button
            type="submit"
            disabled={!compFile || uploading}
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-40"
          >
            <Upload className="h-3.5 w-3.5" />
            {uploading ? 'Analyzing...' : 'Run Drift Analysis'}
          </button>
          {customResult && (
            <button
              type="button"
              onClick={() => {
                setCustomResult(null);
                setUploadError(null);
              }}
              className="rounded-md border border-slate-300 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Reset to Baseline
            </button>
          )}
        </form>
        {uploadError && (
          <div className="mt-3 rounded border border-rose-200 bg-rose-50 p-2.5 text-xs text-rose-800">
            {uploadError}
          </div>
        )}
      </SectionCard>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <MetricCard
          label="Reference Rows"
          value={activeData.reference_rows}
          sublabel={`${activeData.reference_name}`}
          accent="navy"
        />
        <MetricCard
          label="Comparison Rows"
          value={activeData.comparison_rows}
          sublabel={`${activeData.comparison_name}`}
          accent="slate"
        />
        <MetricCard
          label={`Significant PSI (≥${psiSignificant})`}
          value={activeData.summary.significant_psi_features}
          sublabel={`${activeData.summary.moderate_psi_features} moderate (≥${psiModerate})`}
          accent="red"
        />
        <MetricCard
          label={`KS p < ${ksAlpha} Features`}
          value={activeData.summary.ks_significant_features}
          sublabel={`of ${activeData.summary.total_features} features`}
          accent="teal"
        />
      </div>

      <SectionCard
        title="Feature-Level Drift Summary (PSI &amp; Two-Sample KS Test)"
        subtitle={`Invalid zeros & NaNs excluded per feature. Analyzed: ${activeData.analyzed_at_utc ?? 'live'} · Ref SHA-256: ${(activeData.reference_sha256 ?? '').slice(0, 12)}...`}
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Feature</th>
                <th className="px-2 py-2 font-medium">Valid N (Ref / Comp)</th>
                <th className="px-2 py-2 font-medium">Ref Mean ± SD</th>
                <th className="px-2 py-2 font-medium">Comp Mean ± SD</th>
                <th className="px-2 py-2 font-medium">PSI</th>
                <th className="px-2 py-2 font-medium">Status</th>
                <th className="px-2 py-2 font-medium">KS Stat</th>
                <th className="pl-2 py-2 font-medium">KS p-value</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {activeData.features.map((f) => (
                <tr key={f.feature}>
                  <td className="py-2 pr-3 font-medium text-slate-900">{f.feature}</td>
                  <td className="px-2 py-2 font-mono text-[11px] text-slate-600">
                    {f.ref_n} / {f.cur_n}
                  </td>
                  <td className="px-2 py-2 font-mono">
                    {f.ref_mean !== null ? formatMeanStd(f.ref_mean, f.ref_std ?? 0, 2, 'N/A') : 'N/A'}
                  </td>
                  <td className="px-2 py-2 font-mono">
                    {f.cur_mean !== null ? formatMeanStd(f.cur_mean, f.cur_std ?? 0, 2, 'N/A') : 'N/A'}
                  </td>
                  <td className="px-2 py-2 font-mono font-semibold">{formatFixed(f.psi, 4, 'N/A')}</td>
                  <td className="px-2 py-2">
                    <span className={`rounded border px-2 py-0.5 text-[10px] font-semibold ${statusBadge(f.psi_status)}`}>
                      {f.psi_status.replace(/_/g, ' ')}
                    </span>
                  </td>
                  <td className="px-2 py-2 font-mono">{formatFixed(f.ks_statistic, 4, 'N/A')}</td>
                  <td className="pl-2 py-2 font-mono">{formatFixed(f.ks_pvalue, 4, 'N/A')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      <SectionCard
        title={`Visual Distribution Comparison: ${activeSelectedFeature}`}
        subtitle="Percentage of valid observations per bin"
        action={
          <select
            value={activeSelectedFeature}
            onChange={(e) => setSelectedFeature(e.target.value)}
            className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-800"
          >
            {featureOptions.map((f) => (
              <option key={f} value={f}>{f}</option>
            ))}
          </select>
        }
      >
        <ResponsiveContainer width="100%" height={270}>
          <BarChart data={activeData.distributions[activeSelectedFeature] ?? []} margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
            <YAxis unit="%" tick={{ fontSize: 11 }} />
            <Tooltip />
            <Legend verticalAlign="top" height={28} />
            <Bar dataKey="reference_pct" name={activeData.reference_name} fill="#1e3a5f" />
            <Bar dataKey="comparison_pct" name={activeData.comparison_name} fill="#0f766e" />
          </BarChart>
        </ResponsiveContainer>
      </SectionCard>
    </div>
  );
}
