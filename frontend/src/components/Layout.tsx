import { useState, type ReactNode } from 'react';
import {
  Activity,
  BarChart3,
  BookOpen,
  Bot,
  BrainCircuit,
  Database,
  Eye,
  FileText,
  FlaskConical,
  Gauge,
  GitBranch,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  ShieldCheck,
  User as UserIcon,
  X,
} from 'lucide-react';
import type { AuthUser } from '../types/api';

export type PageId =
  | 'overview'
  | 'explorer'
  | 'analytics'
  | 'models'
  | 'predict'
  | 'explainability'
  | 'robustness'
  | 'efficiency'
  | 'experiments'
  | 'drift'
  | 'vision'
  | 'agent'
  | 'model-card'
  | 'research';

export const NAV_GROUPS: Array<{
  heading: string;
  items: Array<{ id: PageId; label: string; icon: typeof LayoutDashboard }>;
}> = [
  {
    heading: 'CORE ANALYTICS',
    items: [
      { id: 'overview', label: 'Overview', icon: LayoutDashboard },
      { id: 'explorer', label: 'Dataset Explorer', icon: Database },
      { id: 'analytics', label: 'Health Analytics', icon: BarChart3 },
      { id: 'models', label: 'Model Comparison', icon: FlaskConical },
      { id: 'predict', label: 'Diabetes Risk Prediction', icon: Activity },
    ],
  },
  {
    heading: 'EXPLAINABLE & RELIABLE AI',
    items: [
      { id: 'explainability', label: 'Explainable AI', icon: BrainCircuit },
      { id: 'robustness', label: 'Robustness Lab', icon: ShieldCheck },
      { id: 'efficiency', label: 'Model Efficiency Lab', icon: Gauge },
      { id: 'drift', label: 'Data Drift Lab', icon: GitBranch },
      { id: 'experiments', label: 'Research Experiments', icon: History },
    ],
  },
  {
    heading: 'ADVANCED AI',
    items: [
      { id: 'vision', label: 'Computer Vision Research Lab', icon: Eye },
      { id: 'agent', label: 'Agentic AI Research Assistant', icon: Bot },
    ],
  },
  {
    heading: 'DOCUMENTATION',
    items: [
      { id: 'model-card', label: 'Model Card', icon: FileText },
      { id: 'research', label: 'Research Profile & Technical Contributions', icon: BookOpen },
    ],
  },
];

export function Layout({
  activePage,
  onSelectPage,
  user,
  onLogout,
  children,
}: {
  activePage: PageId;
  onSelectPage: (id: PageId) => void;
  user?: AuthUser | null;
  onLogout?: () => void;
  children: ReactNode;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const navContent = (
    <div className="flex h-full flex-col justify-between">
      <div>
        <div className="border-b border-slate-200 px-5 py-4">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-md bg-slate-900 text-xs font-bold text-white">
              DP
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-slate-900">DiaPredict</h1>
              <p className="text-[11px] text-slate-500">Explainable Health Analytics</p>
            </div>
          </div>
        </div>
        <nav className="space-y-3 p-3">
          {NAV_GROUPS.map((group) => (
            <div key={group.heading}>
              <div className="px-3 pb-1 text-[10px] font-bold tracking-wider text-slate-400 uppercase">
                {group.heading}
              </div>
              <div className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const active = activePage === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => {
                        onSelectPage(item.id);
                        setMobileOpen(false);
                      }}
                      className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-1.5 text-left text-xs font-medium transition-colors ${
                        active
                          ? 'bg-slate-900 text-white'
                          : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5 shrink-0" />
                      <span className="leading-snug">{item.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>
      </div>
      <div className="space-y-3 p-4 text-[11px] text-slate-500">
        {user && (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
            <div className="flex items-center gap-2">
              <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-slate-900 text-white">
                <UserIcon className="h-3.5 w-3.5" />
              </div>
              <div className="min-w-0 flex-1">
                <p className="truncate font-semibold text-slate-900">{user.full_name}</p>
                <p className="truncate text-[10px] text-slate-500">{user.email}</p>
              </div>
            </div>
            {onLogout && (
              <button
                type="button"
                onClick={onLogout}
                className="mt-2 flex w-full items-center justify-center gap-1.5 rounded border border-slate-300 bg-white py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
              >
                <LogOut className="h-3 w-3" /> Sign Out
              </button>
            )}
          </div>
        )}
        <div>
          <p className="font-medium text-slate-700">Shivansh Dubey</p>
          <p>BIT Durg · Independent ML Research</p>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      <aside className="hidden w-64 shrink-0 border-r border-slate-200 bg-white lg:block">
        <div className="sticky top-0 h-screen overflow-y-auto">{navContent}</div>
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-slate-900/40" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 w-72 overflow-y-auto bg-white shadow-xl">{navContent}</aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-200 bg-white/95 px-4 py-3 backdrop-blur lg:hidden">
          <div className="flex items-center gap-2">
            <div className="flex h-7 w-7 items-center justify-center rounded bg-slate-900 text-xs font-bold text-white">
              DP
            </div>
            <span className="text-sm font-bold text-slate-900">DiaPredict</span>
          </div>
          <button
            onClick={() => setMobileOpen(!mobileOpen)}
            className="rounded-md border border-slate-200 p-1.5 text-slate-700"
            aria-label="Toggle navigation"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 space-y-6 px-4 py-6 sm:px-6 lg:px-8">
          {children}
        </main>
      </div>
    </div>
  );
}
