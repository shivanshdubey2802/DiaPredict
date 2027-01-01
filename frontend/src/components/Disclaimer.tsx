import { ShieldAlert } from 'lucide-react';

export const RESEARCH_DISCLAIMER =
  'Educational research tool only. Model outputs are not clinically validated and must not be used for diagnosis or treatment decisions. Consult a qualified healthcare professional.';

interface DisclaimerProps {
  variant?: 'compact' | 'full';
}

export function Disclaimer({ variant = 'compact' }: DisclaimerProps) {
  if (variant === 'compact') {
    return (
      <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-2 text-xs text-slate-700">
        <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700" />
        <p className="leading-relaxed">{RESEARCH_DISCLAIMER}</p>
      </div>
    );
  }

  return (
    <div className="rounded-lg border border-amber-200 bg-amber-50/80 p-4 text-sm text-slate-800 shadow-xs">
      <div className="flex items-center gap-2 font-semibold text-amber-900">
        <ShieldAlert className="h-4 w-4 shrink-0 text-amber-700" />
        <span>Medical &amp; Research Safety Notice</span>
      </div>
      <p className="mt-1.5 leading-relaxed text-slate-700">{RESEARCH_DISCLAIMER}</p>
    </div>
  );
}
