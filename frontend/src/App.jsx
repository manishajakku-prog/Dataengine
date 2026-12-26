import React, { useState } from 'react';
import {
  LayoutDashboard,
  Search,
  Bot,
  ShieldCheck,
  FlaskConical,
  FolderArchive,
  CarFront,
  Route,
} from 'lucide-react';
import DashboardPage from './pages/DashboardPage';
import SearchPage from './pages/SearchPage';
import AgentConsolePage from './pages/AgentConsolePage';
import AutoLabelReviewPage from './pages/AutoLabelReviewPage';
import SyntheticLabPage from './pages/SyntheticLabPage';
import DatasetsPage from './pages/DatasetsPage';
import VideoAnalysisPage from './pages/VideoAnalysisPage';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'search', label: 'Search', icon: Search },
  { id: 'agent', label: 'Agent Console', icon: Bot },
  { id: 'review', label: 'Auto-Label & Review', icon: ShieldCheck },
  { id: 'synthetic', label: 'Synthetic Lab', icon: FlaskConical },
  { id: 'datasets', label: 'Datasets', icon: FolderArchive },
  { id: 'video-analysis', label: 'Offline Video Analysis', icon: Route },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [agentPrefill, setAgentPrefill] = useState('');

  const handleMineWeakSpot = (prompt) => {
    setAgentPrefill(prompt);
    setActiveTab('agent');
  };

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      {/* Sidebar */}
      <aside className="w-64 shrink-0 border-r border-slate-800 bg-slate-900/50 p-4 flex flex-col">
        <div className="flex items-center gap-2.5 px-2 py-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-cyan-600/20 text-cyan-400">
            <CarFront className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white">FSD Data Engine</div>
            <div className="text-[11px] text-slate-400">Driving Data & QA</div>
          </div>
        </div>

        <nav className="mt-6 flex-1 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`app-nav-button flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium ${
                  active
                    ? 'bg-cyan-600/20 text-cyan-300 border border-cyan-500/30'
                    : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
                }`}
              >
                <Icon className="h-4 w-4" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-[11px] text-slate-400">
          <div className="font-semibold text-slate-300">Pipeline Loop</div>
          <div className="mt-1">Mine → Label & QA → Stress-Test → Feed Back</div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto p-6 lg:p-8">
        <div key={activeTab} className="page-enter mx-auto max-w-7xl">
          {activeTab === 'dashboard' && <DashboardPage />}
          {activeTab === 'search' && <SearchPage />}
          {activeTab === 'agent' && <AgentConsolePage initialTask={agentPrefill} />}
          {activeTab === 'review' && <AutoLabelReviewPage />}
          {activeTab === 'synthetic' && (
            <SyntheticLabPage onMineWeakSpot={handleMineWeakSpot} />
          )}
          {activeTab === 'datasets' && <DatasetsPage />}
          {activeTab === 'video-analysis' && <VideoAnalysisPage />}
        </div>
      </main>
    </div>
  );
}
