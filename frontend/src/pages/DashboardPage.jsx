import React, { useEffect, useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  CartesianGrid,
  ReferenceLine,
} from 'recharts';
import { Database, Layers, CopyCheck, AlertTriangle, RefreshCw, Play, Workflow } from 'lucide-react';
import { api } from '../api';

const PIE_COLORS = ['#38bdf8', '#f59e0b', '#6366f1', '#10b981'];

function StatCard({ title, value, subtitle, icon: Icon, accent = 'text-cyan-400' }) {
  return (
    <div className="motion-card rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-sm">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {title}
        </span>
        <Icon className={`h-5 w-5 ${accent}`} />
      </div>
      <div className="mt-3 text-3xl font-bold text-slate-100">{value}</div>
      {subtitle && <div className="mt-1 text-xs text-slate-400">{subtitle}</div>}
    </div>
  );
}

export default function DashboardPage() {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [ingesting, setIngesting] = useState(false);
  const [ingestMsg, setIngestMsg] = useState('');
  const [runningLoop, setRunningLoop] = useState(false);
  const [loopResult, setLoopResult] = useState(null);
  const [error, setError] = useState('');

  const loadMetrics = async () => {
    setLoading(true);
    setError('');
    try {
      const data = await api.getMetrics();
      setMetrics(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadMetrics();
  }, []);

  const handleIngest = async () => {
    setIngesting(true);
    setIngestMsg('Embedding fleet frames with CLIP & computing quality metadata...');
    setError('');
    try {
      const res = await api.triggerIngest();
      setIngestMsg(res.message || `Ingested ${res.processed} frames.`);
      await loadMetrics();
    } catch (err) {
      setError(err.message);
    } finally {
      setIngesting(false);
    }
  };

  const handleRunFullLoop = async () => {
    setRunningLoop(true);
    setLoopResult(null);
    setError('');
    try {
      const res = await api.runFullLoop();
      setLoopResult(res);
      await loadMetrics();
    } catch (err) {
      setError(err.message);
    } finally {
      setRunningLoop(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-100">Driving Data Overview</h1>
          <p className="text-sm text-slate-400">
            Real-time telemetry, semantic index health, QA flags, and perception robustness.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={loadMetrics}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-sm font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <button
            onClick={handleIngest}
            disabled={ingesting || runningLoop}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-600 px-4 py-2 text-sm font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
          >
            <Play className="h-4 w-4" />
            {ingesting ? 'Ingesting Frames...' : 'Ingest Fleet Frames'}
          </button>
          <button
            onClick={handleRunFullLoop}
            disabled={runningLoop || ingesting}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            <Workflow className="h-4 w-4" />
            {runningLoop ? 'Running Full Loop...' : 'Run Full Loop'}
          </button>
        </div>
      </div>

      {loopResult && (
        <div className="rounded-xl border border-emerald-800/60 bg-emerald-950/30 p-4 text-sm text-emerald-200 space-y-1">
          <div className="font-semibold">
            Closed Loop Complete: {loopResult.initial_dataset}
          </div>
          <div className="text-xs text-emerald-300/90">
            Mined &rarr; Labeled {loopResult.autolabel?.processed ?? 0} frames ({loopResult.autolabel?.flagged ?? 0} flagged) &rarr; Stress-tested {loopResult.synthetic?.frames_tested ?? 0} frames &rarr; Weak spots: {loopResult.synthetic?.weak_spots?.join(', ') || 'none'}
            {loopResult.automatic_feedback?.dataset_name && ` → Auto-mined ${loopResult.automatic_feedback.dataset_name}`}
          </div>
        </div>
      )}

      {ingestMsg && (
        <div className="rounded-lg border border-cyan-800/60 bg-cyan-950/40 px-4 py-3 text-sm text-cyan-200">
          {ingestMsg}
        </div>
      )}
      {error && (
        <div className="rounded-lg border border-rose-800/60 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          title="Frames Ingested"
          value={metrics?.total_frames ?? 0}
          subtitle="Indexed in ChromaDB + SQLite"
          icon={Database}
          accent="text-cyan-400"
        />
        <StatCard
          title="Duplicates Removed"
          value={metrics?.duplicates_removed ?? 0}
          subtitle="Near-duplicate frames pruned"
          icon={CopyCheck}
          accent="text-emerald-400"
        />
        <StatCard
          title="Datasets Curated"
          value={metrics?.datasets_curated ?? 0}
          subtitle="Versioned training exports"
          icon={Layers}
          accent="text-indigo-400"
        />
        <StatCard
          title="Flagged for Review"
          value={metrics?.pending_review ?? 0}
          subtitle={`Flag rate: ${((metrics?.flag_rate ?? 0) * 100).toFixed(1)}% (${metrics?.labels_reviewed ?? 0} resolved)`}
          icon={AlertTriangle}
          accent="text-amber-400"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Time of day split */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="mb-4 text-sm font-semibold text-slate-200">Time-of-Day Distribution</h2>
          <div className="h-64">
            {metrics?.time_of_day_split?.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={metrics.time_of_day_split}
                    dataKey="count"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={50}
                    outerRadius={80}
                    paddingAngle={4}
                    label={({ name, count }) => `${name} (${count})`}
                  >
                    {metrics.time_of_day_split.map((entry, idx) => (
                      <Cell key={entry.name} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '0.5rem',
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center text-xs text-slate-500">
                Ingest frames to view distribution.
              </div>
            )}
          </div>
        </div>

        {/* Flag reasons */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="mb-4 text-sm font-semibold text-slate-200">Telemetry QA Flag Reasons</h2>
          <div className="h-64">
            {metrics?.flag_reasons?.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={metrics.flag_reasons} layout="vertical" margin={{ left: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis type="number" stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                  <YAxis type="category" dataKey="reason" stroke="#94a3b8" fontSize={11} width={115} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '0.5rem',
                    }}
                  />
                  <Bar dataKey="count" fill="#f59e0b" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center text-xs text-slate-500">
                Run Auto-Label & QA to populate flag reasons.
              </div>
            )}
          </div>
        </div>

        {/* Robustness retention */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="mb-4 text-sm font-semibold text-slate-200">
            Detector Retention per Variation
          </h2>
          <div className="h-64">
            {metrics?.robustness_by_variation?.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={metrics.robustness_by_variation}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="variation" stroke="#94a3b8" fontSize={11} />
                  <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={12} />
                  <Tooltip
                    formatter={(val) => `${(Number(val) * 100).toFixed(1)}%`}
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '0.5rem',
                    }}
                  />
                  <ReferenceLine y={0.7} stroke="#ef4444" strokeDasharray="4 4" />
                  <Bar dataKey="retention" radius={[4, 4, 0, 0]}>
                    {metrics.robustness_by_variation.map((entry) => (
                      <Cell
                        key={entry.variation}
                        fill={entry.is_weak_spot ? '#ef4444' : '#10b981'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center text-xs text-slate-500">
                Run a Synthetic Lab stress test to view retention.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
