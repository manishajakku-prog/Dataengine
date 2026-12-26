import React, { useEffect, useState } from 'react';
import { Download, FolderArchive } from 'lucide-react';
import { api } from '../api';

export default function DatasetsPage() {
  const [datasets, setDatasets] = useState([]);
  const [error, setError] = useState('');

  useEffect(() => {
    const load = async () => {
      try {
        const res = await api.getDatasets();
        setDatasets(res.datasets || []);
      } catch (err) {
        setError(err.message);
      }
    };
    load();
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-100">Curated Datasets</h1>
        <p className="text-sm text-slate-400">
          Versioned, deduplicated training dataset exports with telemetry and QA labels.
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-800/60 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {datasets.length === 0 ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-10 text-center text-sm text-slate-400">
          No datasets exported yet. Use Search or the Agent Console to curate your first dataset.
        </div>
      ) : (
        <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 bg-slate-950/60 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-4 py-3">Dataset Name</th>
                <th className="px-4 py-3">Version</th>
                <th className="px-4 py-3">Frames</th>
                <th className="px-4 py-3">Dupes Removed</th>
                <th className="px-4 py-3">Created</th>
                <th className="px-4 py-3 text-right">Export</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {datasets.map((ds) => (
                <tr key={ds.name} className="hover:bg-slate-800/40">
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2 font-medium text-slate-100">
                      <FolderArchive className="h-4 w-4 text-cyan-400" />
                      {ds.name}
                    </div>
                    {ds.description && (
                      <div className="mt-0.5 text-xs text-slate-400">{ds.description}</div>
                    )}
                  </td>
                  <td className="px-4 py-3 text-slate-300">v{ds.version}</td>
                  <td className="px-4 py-3 font-semibold text-slate-200">{ds.frame_count}</td>
                  <td className="px-4 py-3 text-emerald-400">{ds.duplicates_removed}</td>
                  <td className="px-4 py-3 text-xs text-slate-400">
                    {new Date(ds.created_at).toLocaleString()}
                  </td>
                  <td className="px-4 py-3 text-right">
                    <a
                      href={api.datasetDownloadUrl(ds.name)}
                      download={`${ds.name}.json`}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-200 hover:bg-slate-700"
                    >
                      <Download className="h-3.5 w-3.5" />
                      JSON
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
