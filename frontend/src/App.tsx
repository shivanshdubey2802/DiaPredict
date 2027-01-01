import { Component, Suspense, lazy, useEffect, useState, type ReactNode } from 'react';
import { Layout, type PageId } from './components/Layout';
import { LoadingState } from './components/UI';
import { LoginPage, SignupPage } from './pages/AuthPages';
import { LandingPage } from './pages/LandingPage';
import { api, setAuthToken } from './services/api';
import type { AuthUser } from './types/api';

const VALID_PAGES = new Set<PageId>([
  'overview', 'explorer', 'analytics', 'models', 'predict',
  'explainability', 'robustness', 'efficiency', 'experiments', 'drift',
  'vision', 'agent', 'model-card', 'research',
]);

type PublicView = 'landing' | 'login' | 'signup';

function isBrowserRefresh(): boolean {
  try {
    const entries = performance.getEntriesByType?.('navigation') as PerformanceNavigationTiming[] | undefined;
    if (entries && entries.length > 0) {
      return entries[0].type === 'reload';
    }
  } catch {
    // ignore performance API errors
  }
  return false;
}

function readInitialPage(): PageId {
  if (isBrowserRefresh()) return 'overview';
  const hash = window.location.hash.replace(/^#\/?/, '') as PageId;
  if (VALID_PAGES.has(hash)) return hash;
  const qp = new URLSearchParams(window.location.search).get('page') as PageId | null;
  if (qp && VALID_PAGES.has(qp)) return qp;
  return 'overview';
}

function readInitialPublicView(): PublicView {
  if (isBrowserRefresh()) return 'login';
  const hash = window.location.hash.replace(/^#\/?/, '');
  const qp = new URLSearchParams(window.location.search).get('page') as PageId | null;
  if (hash === 'login') return 'login';
  if (hash === 'signup') return 'signup';
  if (VALID_PAGES.has(hash as PageId) || (qp && VALID_PAGES.has(qp))) return 'login'; // protect dashboard routes
  return 'landing';
}

const OverviewPage = lazy(() => import('./pages/OverviewPage').then((m) => ({ default: m.OverviewPage })));
const DatasetExplorerPage = lazy(() => import('./pages/DatasetExplorerPage').then((m) => ({ default: m.DatasetExplorerPage })));
const HealthAnalyticsPage = lazy(() => import('./pages/HealthAnalyticsPage').then((m) => ({ default: m.HealthAnalyticsPage })));
const ModelComparisonPage = lazy(() => import('./pages/ModelComparisonPage').then((m) => ({ default: m.ModelComparisonPage })));
const PredictionPage = lazy(() => import('./pages/PredictionPage').then((m) => ({ default: m.PredictionPage })));
const ExplainableAIPage = lazy(() => import('./pages/ExplainableAIPage').then((m) => ({ default: m.ExplainableAIPage })));
const RobustnessLabPage = lazy(() => import('./pages/RobustnessLabPage').then((m) => ({ default: m.RobustnessLabPage })));
const EfficiencyLabPage = lazy(() => import('./pages/EfficiencyLabPage').then((m) => ({ default: m.EfficiencyLabPage })));
const ExperimentsPage = lazy(() => import('./pages/ExperimentsPage').then((m) => ({ default: m.ExperimentsPage })));
const DataDriftPage = lazy(() => import('./pages/DataDriftPage').then((m) => ({ default: m.DataDriftPage })));
const VisionLabPage = lazy(() => import('./pages/VisionLabPage').then((m) => ({ default: m.VisionLabPage })));
const AgentAssistantPage = lazy(() => import('./pages/AgentAssistantPage').then((m) => ({ default: m.AgentAssistantPage })));
const ModelCardPage = lazy(() => import('./pages/ModelCardPage').then((m) => ({ default: m.ModelCardPage })));
const ResearchProfilePage = lazy(() => import('./pages/ResearchProfilePage').then((m) => ({ default: m.ResearchProfilePage })));

class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <div className="m-6 rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-900">
          <h2 className="font-semibold">Unexpected UI Error</h2>
          <p className="mt-1 font-mono text-xs">{this.state.error.message}</p>
        </div>
      );
    }
    return this.props.children;
  }
}

export default function App() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [publicView, setPublicView] = useState<PublicView>(readInitialPublicView);
  const [page, setPage] = useState<PageId>(readInitialPage);

  useEffect(() => {
    // On browser refresh (F5 / Ctrl+R) or direct protected URL access while unauthenticated,
    // clear any client session token and normalize the URL to #login without a redirect loop.
    if (isBrowserRefresh()) {
      setAuthToken(null);
      if (window.location.hash !== '#login') {
        window.history.replaceState(null, '', '#login');
      }
      return;
    }
    const hash = window.location.hash.replace(/^#\/?/, '');
    const qp = new URLSearchParams(window.location.search).get('page') as PageId | null;
    if (VALID_PAGES.has(hash as PageId) || (qp && VALID_PAGES.has(qp))) {
      window.history.replaceState(null, '', '#login');
    }
  }, []);

  useEffect(() => {
    const onHashChange = () => {
      const h = window.location.hash.replace(/^#\/?/, '');
      if (user) {
        if (VALID_PAGES.has(h as PageId)) setPage(h as PageId);
      } else {
        if (h === 'login' || h === 'signup' || h === 'landing') {
          setPublicView(h as PublicView);
        } else if (VALID_PAGES.has(h as PageId)) {
          setPublicView('login');
          window.history.replaceState(null, '', '#login');
        }
      }
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, [user]);

  const navigate = (next: PageId) => {
    setPage(next);
    if (window.location.hash !== `#${next}`) {
      window.history.replaceState(null, '', `#${next}`);
    }
  };

  const openPublic = (view: PublicView) => {
    setPublicView(view);
    window.history.replaceState(null, '', `#${view}`);
  };

  const handleAuthSuccess = (authedUser: AuthUser) => {
    setUser(authedUser);
    const target = VALID_PAGES.has(page) ? page : 'overview';
    setPage(target);
    window.history.replaceState(null, '', `#${target}`);
  };

  const handleLogout = async () => {
    try {
      await api.logout();
    } catch {
      // ignore network error on logout; clear client token
    } finally {
      setAuthToken(null);
      setUser(null);
      setPage('overview');
      openPublic('login');
    }
  };

  if (!user) {
    if (publicView === 'login') {
      return (
        <LoginPage
          onSuccess={handleAuthSuccess}
          onSwitchSignup={() => openPublic('signup')}
          onBack={() => openPublic('landing')}
        />
      );
    }
    if (publicView === 'signup') {
      return (
        <SignupPage
          onSuccess={handleAuthSuccess}
          onSwitchLogin={() => openPublic('login')}
          onBack={() => openPublic('landing')}
        />
      );
    }
    return <LandingPage onLogin={() => openPublic('login')} onSignup={() => openPublic('signup')} />;
  }

  const renderPage = () => {
    switch (page) {
      case 'overview':
        return <OverviewPage onNavigate={navigate} />;
      case 'explorer':
        return <DatasetExplorerPage />;
      case 'analytics':
        return <HealthAnalyticsPage />;
      case 'models':
        return <ModelComparisonPage />;
      case 'predict':
        return <PredictionPage />;
      case 'explainability':
        return <ExplainableAIPage />;
      case 'robustness':
        return <RobustnessLabPage />;
      case 'efficiency':
        return <EfficiencyLabPage />;
      case 'experiments':
        return <ExperimentsPage />;
      case 'drift':
        return <DataDriftPage />;
      case 'vision':
        return <VisionLabPage />;
      case 'agent':
        return <AgentAssistantPage />;
      case 'model-card':
        return <ModelCardPage />;
      case 'research':
        return <ResearchProfilePage onNavigate={navigate} />;
    }
  };

  return (
    <ErrorBoundary>
      <Layout activePage={page} onSelectPage={navigate} user={user} onLogout={() => void handleLogout()}>
        <Suspense fallback={<LoadingState message="Loading module..." />}>
          {renderPage()}
        </Suspense>
      </Layout>
    </ErrorBoundary>
  );
}
