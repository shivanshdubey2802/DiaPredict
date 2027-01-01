import { ArrowRight } from 'lucide-react';

const STAGES = [
  { title: 'Dataset', sub: 'Pima CSV (768 × 9)' },
  { title: 'Data Validation', sub: 'Schema & range checks' },
  { title: 'Preprocessing Pipeline', sub: 'ZeroToNaN → Impute → Scale' },
  { title: 'ML Models', sub: 'LR · RF · Calibrated SVM' },
  { title: 'Model Evaluation', sub: '5-fold CV & held-out test' },
  { title: 'Explainability', sub: 'Permutation, Shapley & What-If' },
  { title: 'Risk Analytics Dashboard', sub: 'FastAPI + React/Vite UI' },
];

export function ArchitectureDiagram() {
  return (
    <div className="overflow-x-auto rounded-xl border border-slate-200 bg-slate-50/70 p-4">
      <div className="flex min-w-max items-center gap-2">
        {STAGES.map((stage, idx) => (
          <div key={stage.title} className="flex items-center gap-2">
            <div className="w-40 rounded-lg border border-slate-300 bg-white px-3 py-2.5 shadow-2xs">
              <div className="text-[11px] font-semibold tracking-wide text-teal-800 uppercase">
                Stage {idx + 1}
              </div>
              <div className="mt-0.5 text-xs font-semibold text-slate-900">{stage.title}</div>
              <div className="mt-0.5 text-[11px] text-slate-500">{stage.sub}</div>
            </div>
            {idx < STAGES.length - 1 && (
              <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
