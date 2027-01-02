import { useState, type ReactNode } from 'react';
import { AlertCircle, Database, Loader2, RefreshCw } from 'lucide-react';
import { api } from '../services/api';

export function MetricCard({
  label,
  value,
  sublabel,
  accent = 'navy',
}: {
  label: string;
  value: string | number;
  sublabel?: string;
  accent?: 'navy' | 'teal' | 'red' | 'slate';
}) {
  const accentMap = {
    navy: 'border-t-slate-800',
    teal: 'border-t-teal-600',
    red: 'border-t-rose-600',
    slate: 'border-t-slate-400',
  };
  return (
    <div className={`rounded-lg border border-slate-200 border-t-2 ${accentMap[accent]} bg-white p-4 shadow-xs`}>
      <p className="text-xs font-medium tracking-wide text-slate-500 uppercase">{label}</p>
      <p className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">{value}</p>
      {sublabel && <p className="mt-1 text-xs text-slate-500">{sublabel}</p>}
    </div>
  );
}

export function SectionCard({
  title,
  subtitle,
  action,
  children,
}: {
  title: string;
  subtitle?: string;
  action?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-2 border-b border-slate-100 pb-3">
        <div>
          <h2 className="text-base font-semibold text-slate-900">{title}</h2>
          {subtitle && <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}

export function LoadingState({ message = 'Loading live backend results...' }: { message?: string }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white py-16 text-slate-600">
      <Loader2 className="h-6 w-6 animate-spin text-teal-700" />
      <p className="mt-3 text-sm font-medium">{message}</p>
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  const [training, setTraining] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);
  const lower = message.toLowerCase();
  const isNoDataset = lower.includes('no active dataset');
  const isTrainingRequired = lower.includes('train models') || lower.includes('not been trained') || lower.includes('training required');

  const handleTrainNow = async () => {
    setTraining(true);
    setTrainError(null);
    try {
      await api.trainActiveDataset(true);
      onRetry?.();
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : 'Model training failed');
    } finally {
      setTraining(false);
    }
  };

  if (isNoDataset || isTrainingRequired) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-slate-900 shadow-xs">
        <div className="flex items-start gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-slate-100 text-slate-700">
            <Database className="h-4.5 w-4.5" />
          </div>
          <div className="flex-1">
            <h3 className="text-sm font-semibold text-slate-900">
              {isNoDataset ? 'No Active Dataset Loaded' : 'Model Training Required'}
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">{message}</p>
            {trainError && (
              <div className="mt-2 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                {trainError}
              </div>
            )}
            <div className="mt-4 flex flex-wrap items-center gap-2">
              {isTrainingRequired && (
                <button
                  type="button"
                  disabled={training}
                  onClick={handleTrainNow}
                  className="inline-flex items-center gap-1.5 rounded-md bg-teal-700 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-teal-800 disabled:opacity-60"
                >
                  {training && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  {training ? 'Training Models...' : 'Train Models Now'}
                </button>
              )}
              <button
                type="button"
                onClick={() => {
                  window.location.hash = isNoDataset ? '#explorer' : '#overview';
                }}
                className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-slate-800"
              >
                {isNoDataset ? 'Go to Dataset Explorer' : 'Go to Research Overview'}
              </button>
              {onRetry && (
                <button
                  type="button"
                  disabled={training}
                  onClick={onRetry}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Retry
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-rose-200 bg-rose-50/70 p-5 text-rose-900">
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" />
        <div className="flex-1">
          <h3 className="text-sm font-semibold">Unable to load data from FastAPI backend</h3>
          <p className="mt-1 text-xs text-rose-800">{message}</p>
          {onRetry && (
            <button
              onClick={onRetry}
              className="mt-3 inline-flex items-center gap-1.5 rounded-md border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-800 hover:bg-rose-50"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
