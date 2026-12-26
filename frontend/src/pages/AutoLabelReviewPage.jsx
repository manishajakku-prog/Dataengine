import React, { useEffect, useState } from 'react';
import { Check, Edit3, Play, ShieldAlert } from 'lucide-react';
import { api, mediaUrl } from '../api';

export default function AutoLabelReviewPage() {
  const [items, setItems] = useState([]);
  const [limit, setLimit] = useState(12);
  const [running, setRunning] = useState(false);
  const [runSummary, setRunSummary] = useState('');
  const [error, setError] = useState('');
  const [editingId, setEditingId] = useState(null);
  const [editForm, setEditForm] = useState({
    ego_state: 'moving',
    weather: 'clear',
    hazard: 'none',
    reviewer_notes: '',
  });

  const loadQueue = async () => {
    try {
      const data = await api.getReviewQueue('pending');
      setItems(data.items || []);
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    loadQueue();
  }, []);

  const handleRunAutolabel = async () => {
    setRunning(true);
    setError('');
    setRunSummary('');
    try {
      const res = await api.runAutolabel(limit);
      setRunSummary(
        `Labeled ${res.processed} frames: ${res.approved_automatically} auto-approved, ${res.flagged} flagged for human review.`
      );
      await loadQueue();
    } catch (err) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  const handleApprove = async (id) => {
    try {
      await api.resolveReview(id, { action: 'approve', reviewer_notes: 'Verified by human QA' });
      await loadQueue();
    } catch (err) {
      setError(err.message);
    }
  };

  const openEdit = (item) => {
    setEditingId(item.id);
    setEditForm({
      ego_state: item.label?.ego_state || 'moving',
      weather: item.label?.weather || 'clear',
      hazard: item.label?.hazard || 'none',
      reviewer_notes: 'Corrected after telemetry cross-check',
    });
  };

  const handleSaveEdit = async (id) => {
    try {
      await api.resolveReview(id, {
        action: 'correct',
        ego_state: editForm.ego_state,
        weather: editForm.weather,
        hazard: editForm.hazard,
        reviewer_notes: editForm.reviewer_notes,
      });
      setEditingId(null);
      await loadQueue();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-100">Auto-Label & Telemetry QA Review</h1>
          <p className="text-sm text-slate-400">
            Gemini VLM pre-labels frames, cross-checks against speed/decel telemetry, and flags
            mismatches.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <select
            value={limit}
            onChange={(e) => setLimit(Number(e.target.value))}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-200"
          >
            <option value={8}>8 frames</option>
            <option value={12}>12 frames</option>
            <option value={25}>25 frames</option>
            <option value={50}>50 frames</option>
          </select>
          <button
            onClick={handleRunAutolabel}
            disabled={running}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-600 px-4 py-2 text-sm font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
          >
            <Play className="h-4 w-4" />
            {running ? 'Labeling & Checking QA...' : 'Run Auto-Label & QA'}
          </button>
        </div>
      </div>

      {runSummary && (
        <div className="rounded-lg border border-cyan-800/60 bg-cyan-950/40 px-4 py-3 text-sm text-cyan-200">
          {runSummary}
        </div>
      )}
      {error && (
        <div className="rounded-lg border border-rose-800/60 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {items.length === 0 ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-10 text-center text-sm text-slate-400">
          No pending flagged frames in the QA queue. Run Auto-Label & QA to inspect frames.
        </div>
      ) : (
        <div className="space-y-4">
          {items.map((item) => (
            <div
              key={item.id}
              className="grid grid-cols-1 gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:grid-cols-12"
            >
              <div className="lg:col-span-3">
                <img
                  src={mediaUrl(item.image_url)}
                  alt={item.frame_id}
                  className="aspect-video w-full rounded-lg border border-slate-800 object-cover"
                />
                <div className="mt-2 truncate text-xs font-mono text-slate-400">
                  {item.frame_id}
                </div>
              </div>

              <div className="space-y-2 lg:col-span-4">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  VLM Label
                </div>
                <div className="rounded-lg bg-slate-950 p-3 text-xs space-y-1">
                  <div>
                    <span className="text-slate-400">Ego State:</span>{' '}
                    <span className="font-semibold text-slate-100">{item.label?.ego_state}</span>
                  </div>
                  <div>
                    <span className="text-slate-400">Weather:</span>{' '}
                    <span className="font-semibold text-slate-100">{item.label?.weather}</span>
                  </div>
                  <div>
                    <span className="text-slate-400">Hazard:</span>{' '}
                    <span className="font-semibold text-amber-300">{item.label?.hazard}</span>
                  </div>
                  <div>
                    <span className="text-slate-400">Confidence:</span>{' '}
                    <span className="font-semibold text-cyan-300">
                      {((item.label?.confidence ?? 0) * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="pt-1 text-slate-400">
                    Objects:{' '}
                    {(item.label?.objects || [])
                      .map((o) => `${o.count}x ${o.type}`)
                      .join(', ') || 'none'}
                  </div>
                </div>
              </div>

              <div className="space-y-2 lg:col-span-3">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Telemetry & QA Flags
                </div>
                <div className="rounded-lg bg-slate-950 p-3 text-xs space-y-2">
                  <div className="flex justify-between text-slate-300">
                    <span>Speed: {item.telemetry?.speed_kmh ?? 'N/A'} km/h</span>
                    <span>Decel: {item.telemetry?.decel_ms2 ?? 'N/A'} m/s²</span>
                  </div>
                  <div className="space-y-1">
                    {item.flag_reasons.map((r, idx) => (
                      <div
                        key={idx}
                        className="flex items-start gap-1.5 rounded bg-amber-950/50 px-2 py-1 text-amber-300"
                      >
                        <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        <span>{r}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div className="flex flex-col justify-center gap-2 lg:col-span-2">
                {editingId === item.id ? (
                  <div className="space-y-2 rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-xs">
                    <input
                      value={editForm.ego_state}
                      onChange={(e) => setEditForm({ ...editForm, ego_state: e.target.value })}
                      placeholder="ego_state"
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                    />
                    <input
                      value={editForm.weather}
                      onChange={(e) => setEditForm({ ...editForm, weather: e.target.value })}
                      placeholder="weather"
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                    />
                    <input
                      value={editForm.hazard}
                      onChange={(e) => setEditForm({ ...editForm, hazard: e.target.value })}
                      placeholder="hazard"
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                    />
                    <div className="flex gap-1.5">
                      <button
                        onClick={() => handleSaveEdit(item.id)}
                        className="flex-1 rounded bg-cyan-600 py-1 font-semibold text-white hover:bg-cyan-500"
                      >
                        Save
                      </button>
                      <button
                        onClick={() => setEditingId(null)}
                        className="rounded border border-slate-700 px-2 py-1 text-slate-300"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <button
                      onClick={() => handleApprove(item.id)}
                      className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
                    >
                      <Check className="h-3.5 w-3.5" />
                      Approve
                    </button>
                    <button
                      onClick={() => openEdit(item)}
                      className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-semibold text-slate-200 hover:bg-slate-700"
                    >
                      <Edit3 className="h-3.5 w-3.5" />
                      Correct Label
                    </button>
                  </>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
