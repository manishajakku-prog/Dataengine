import React, { useState } from 'react';
import { Search as SearchIcon, PlusCircle, Check } from 'lucide-react';
import { api, mediaUrl } from '../api';

export default function SearchPage() {
  const [query, setQuery] = useState('pedestrian crossing at night');
  const [timeOfDay, setTimeOfDay] = useState('');
  const [nResults, setNResults] = useState(12);
  const [results, setResults] = useState([]);
  const [selectedIds, setSelectedIds] = useState(new Set());
  const [datasetName, setDatasetName] = useState('manual_curated_set');
  const [loading, setLoading] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');
  const [error, setError] = useState('');

  const handleSearch = async (e) => {
    e?.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError('');
    setStatusMsg('');
    try {
      const data = await api.searchFrames(query.trim(), nResults, timeOfDay);
      setResults(data.results || []);
      setSelectedIds(new Set());
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const toggleSelect = (frameId) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(frameId)) next.delete(frameId);
      else next.add(frameId);
      return next;
    });
  };

  const handleAddToDataset = async () => {
    const idsToExport =
      selectedIds.size > 0 ? Array.from(selectedIds) : results.map((r) => r.frame_id);
    if (idsToExport.length === 0) return;

    setError('');
    try {
      const res = await api.createDataset({
        name: datasetName || 'manual_curated_set',
        frame_ids: idsToExport,
        description: `Search query: "${query}" (${timeOfDay || 'all times'})`,
        dedupe: true,
      });
      setStatusMsg(
        `Exported ${res.dataset_name} (${res.frame_count} frames, ${res.duplicates_removed} duplicates removed).`
      );
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-100">Semantic Fleet Search</h1>
        <p className="text-sm text-slate-400">
          CLIP ViT-B-32 text-to-image retrieval with metadata filtering and dataset curation.
        </p>
      </div>

      <form
        onSubmit={handleSearch}
        className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4"
      >
        <div className="relative flex-1 min-w-[240px]">
          <SearchIcon className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="e.g. road construction with orange cones, sun glare, cyclist..."
            className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pl-9 pr-3 text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
          />
        </div>

        <select
          value={timeOfDay}
          onChange={(e) => setTimeOfDay(e.target.value)}
          className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200 focus:border-cyan-500 focus:outline-none"
        >
          <option value="">All Times of Day</option>
          <option value="day">Day</option>
          <option value="dusk">Dusk</option>
          <option value="night">Night</option>
        </select>

        <select
          value={nResults}
          onChange={(e) => setNResults(Number(e.target.value))}
          className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200 focus:border-cyan-500 focus:outline-none"
        >
          <option value={8}>Top 8</option>
          <option value={12}>Top 12</option>
          <option value={24}>Top 24</option>
        </select>

        <button
          type="submit"
          disabled={loading}
          className="rounded-lg bg-cyan-600 px-4 py-2 text-sm font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
        >
          {loading ? 'Searching...' : 'Search'}
        </button>
      </form>

      {results.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/50 px-4 py-3">
          <div className="text-sm text-slate-300">
            Found <span className="font-semibold text-white">{results.length}</span> frames
            {selectedIds.size > 0 && ` (${selectedIds.size} selected)`}
          </div>
          <div className="flex items-center gap-2">
            <input
              type="text"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
              placeholder="dataset_name"
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
            />
            <button
              onClick={handleAddToDataset}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-sm font-semibold text-white hover:bg-emerald-500"
            >
              <PlusCircle className="h-4 w-4" />
              Add {selectedIds.size > 0 ? 'Selected' : 'All'} to Dataset
            </button>
          </div>
        </div>
      )}

      {statusMsg && (
        <div className="rounded-lg border border-emerald-800/60 bg-emerald-950/40 px-4 py-3 text-sm text-emerald-200">
          {statusMsg}
        </div>
      )}
      {error && (
        <div className="rounded-lg border border-rose-800/60 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        {results.map((item) => {
          const isSelected = selectedIds.has(item.frame_id);
          return (
            <div
              key={item.frame_id}
              onClick={() => toggleSelect(item.frame_id)}
              className={`group cursor-pointer overflow-hidden rounded-xl border transition ${
                isSelected
                  ? 'border-cyan-400 bg-slate-900 ring-1 ring-cyan-400'
                  : 'border-slate-800 bg-slate-900/70 hover:border-slate-600'
              }`}
            >
              <div className="relative aspect-video bg-slate-950">
                <img
                  src={mediaUrl(item.image_url)}
                  alt={item.frame_id}
                  className="h-full w-full object-cover"
                />
                <div className="absolute left-2 top-2 rounded-md bg-slate-950/85 px-2 py-0.5 text-xs font-semibold text-cyan-300">
                  Score: {(item.score * 100).toFixed(1)}%
                </div>
                <div className="absolute right-2 top-2 flex h-6 w-6 items-center justify-center rounded-full border border-slate-600 bg-slate-950/80">
                  {isSelected && <Check className="h-3.5 w-3.5 text-cyan-400" />}
                </div>
              </div>
              <div className="p-3">
                <div className="truncate text-xs font-semibold text-slate-200">
                  {item.frame_id}
                </div>
                <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-400">
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 uppercase">
                    {item.time_of_day}
                  </span>
                  <span>Blur: {item.blur_score.toFixed(0)}</span>
                  <span>
                    {item.speed_kmh !== null ? `${item.speed_kmh} km/h` : 'No telem'}
                  </span>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
