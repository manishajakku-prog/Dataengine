import React, { useEffect, useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  ReferenceLine,
  Cell,
} from 'recharts';
import { FlaskConical, ArrowRightCircle, AlertTriangle } from 'lucide-react';
import { api, mediaUrl } from '../api';

export default function SyntheticLabPage({ onMineWeakSpot }) {
  const [datasets, setDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState('');
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);
  const [selectedVariation, setSelectedVariation] = useState('rain');
  const [error, setError] = useState('');

  useEffect(() => {
    const init = async () => {
      try {
        const dsRes = await api.getDatasets();
        const list = dsRes.datasets || [];
        setDatasets(list);
        if (list.length > 0) setSelectedDataset(list[0].name);

        const latest = await api.getLatestSynthetic();
        if (latest?.run_id) setResult(latest);
      } catch (err) {
        setError(err.message);
      }
    };
    init();
  }, []);

  const handleRun = async () => {
    if (!selectedDataset) return;
    setRunning(true);
    setError('');
    try {
      const res = await api.runSynthetic(selectedDataset, 8);
      setResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-100">Synthetic Robustness Lab</h1>
          <p className="text-sm text-slate-400">
            Generate rain, fog, glare, night, and motion-blur variants and test YOLOv8n detection
            retention.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <select
            value={selectedDataset}
            onChange={(e) => setSelectedDataset(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-200"
          >
            {datasets.length === 0 && <option value="">No datasets yet</option>}
            {datasets.map((d) => (
              <option key={d.name} value={d.name}>
                {d.name} ({d.frame_count} frames)
              </option>
            ))}
          </select>

          <button
            onClick={handleRun}
            disabled={running || !selectedDataset}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-600 px-4 py-2 text-sm font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
          >
            <FlaskConical className="h-4 w-4" />
            {running ? 'Running Stress Test...' : 'Run Stress Test'}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-800/60 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {result && result.summary?.length > 0 && (
        <div className="space-y-6">
          {/* Weak spot banner + feedback action */}
          {result.weak_spots?.length > 0 && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-800/60 bg-rose-950/30 p-4">
              <div className="flex items-center gap-2 text-sm text-rose-200">
                <AlertTriangle className="h-5 w-5 text-rose-400" />
                <span>
                  Weak spots detected (&lt;70% retention):{' '}
                  <strong className="uppercase">{result.weak_spots.join(', ')}</strong>
                </span>
              </div>
              <div className="flex flex-wrap gap-2">
                {result.weak_spots.map((ws) => (
                  <button
                    key={ws}
                    onClick={() =>
                      onMineWeakSpot(
                        `Mine more ${ws.replace('_', ' ')} edge cases and difficult visibility frames, dedupe, and export a robustness training set`
                      )
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-500"
                  >
                    <ArrowRightCircle className="h-3.5 w-3.5" />
                    Mine more like {ws}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Retention Bar Chart */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
            <h2 className="mb-4 text-sm font-semibold text-slate-200">
              YOLOv8n Detection Retention by Variation (Dataset: {result.dataset_name})
            </h2>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={result.summary}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="variation" stroke="#94a3b8" fontSize={12} />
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
                    {result.summary.map((entry) => (
                      <Cell
                        key={entry.variation}
                        fill={entry.is_weak_spot ? '#ef4444' : '#10b981'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Side-by-side comparison */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-sm font-semibold text-slate-200">
                Original vs. Synthetic Variant Comparison
              </h2>
              <div className="flex flex-wrap gap-1.5">
                {['rain', 'fog', 'glare', 'night', 'motion_blur'].map((v) => (
                  <button
                    key={v}
                    onClick={() => setSelectedVariation(v)}
                    className={`rounded-lg px-3 py-1 text-xs font-medium uppercase ${
                      selectedVariation === v
                        ? 'bg-cyan-600 text-white'
                        : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                    }`}
                  >
                    {v}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {(result.samples || []).slice(0, 4).map((sample) => {
                const variant = (sample.variants || []).find(
                  (v) => v.variation === selectedVariation
                );
                if (!variant) return null;
                return (
                  <div
                    key={sample.frame_id}
                    className="rounded-lg border border-slate-800 bg-slate-950 p-3 space-y-2"
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono text-slate-300">{sample.frame_id}</span>
                      <span
                        className={`rounded px-2 py-0.5 font-semibold ${
                          variant.is_weak_spot
                            ? 'bg-rose-950 text-rose-300'
                            : 'bg-emerald-950 text-emerald-300'
                        }`}
                      >
                        Retention: {(variant.retention * 100).toFixed(0)}% ({variant.var_total}/
                        {variant.orig_total} dets)
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <div className="mb-1 text-[11px] text-slate-400">Original</div>
                        <img
                          src={mediaUrl(sample.original_image_url)}
                          alt="Original"
                          className="aspect-video w-full rounded object-cover"
                        />
                      </div>
                      <div>
                        <div className="mb-1 text-[11px] text-slate-400 uppercase">
                          {selectedVariation}
                        </div>
                        <img
                          src={mediaUrl(variant.variant_image_url)}
                          alt={selectedVariation}
                          className="aspect-video w-full rounded object-cover"
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
