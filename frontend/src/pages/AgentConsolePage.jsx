import React, { useEffect, useState } from 'react';
import { Bot, Send, Terminal, CheckCircle2, Sparkles, Download } from 'lucide-react';
import { api } from '../api';

const EXAMPLE_PROMPTS = [
  'Build a training set of night-time pedestrian and glare edge cases',
  'Mine road construction zones and stalled vehicles, dedupe, and export',
  'Curate a dataset of cyclists swerving at dusk and heavy rain traffic',
];

export default function AgentConsolePage({ initialTask = '' }) {
  const [task, setTask] = useState(
    initialTask || 'Build a training set of night-time pedestrian and glare edge cases'
  );
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const exportStep = [...(result?.steps || [])]
    .reverse()
    .find((step) => step.tool === 'export_dataset' && step.result?.dataset_name);
  const trainingFrameIds = Array.isArray(exportStep?.args?.frame_ids)
    ? exportStep.args.frame_ids
    : [];

  useEffect(() => {
    if (initialTask) {
      setTask(initialTask);
    }
  }, [initialTask]);

  const handleRun = async (e) => {
    e?.preventDefault();
    if (!task.trim()) return;
    setRunning(true);
    setError('');
    setResult(null);
    try {
      const data = await api.runAgent(task.trim());
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-100">Edge-Case Mining Agent Console</h1>
        <p className="text-sm text-slate-400">
          Gemini 3.5 Flash Lite tool-calling agent that searches, mines, deduplicates, and exports
          curated datasets.
        </p>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
        <div className="flex flex-wrap gap-2">
          {EXAMPLE_PROMPTS.map((prompt) => (
            <button
              key={prompt}
              type="button"
              onClick={() => setTask(prompt)}
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-xs text-slate-300 hover:border-cyan-500 hover:text-cyan-300"
            >
              <Sparkles className="h-3 w-3 text-cyan-400" />
              {prompt}
            </button>
          ))}
        </div>

        <form onSubmit={handleRun} className="flex flex-col gap-3 sm:flex-row">
          <input
            type="text"
            value={task}
            onChange={(e) => setTask(e.target.value)}
            placeholder="Describe the edge-case dataset you want the agent to curate..."
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-4 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={running}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-cyan-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            {running ? 'Agent Running...' : 'Run Mining Agent'}
          </button>
        </form>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-800/60 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {running && (
        <div className="rounded-xl border border-cyan-800/50 bg-slate-900/70 p-6 text-sm text-cyan-300 animate-pulse">
          Executing Gemini tool-calling loop (mining → deduplication → export)...
        </div>
      )}

      {result && (
        <div className="space-y-6">
          {/* Final summary */}
          <div className="rounded-xl border border-emerald-800/60 bg-emerald-950/20 p-5">
            <div className="flex items-center gap-2 text-emerald-400 font-semibold text-sm">
              <CheckCircle2 className="h-4 w-4" />
              Agent Final Summary
              {result.dataset_name && (
                <span className="ml-2 rounded bg-emerald-900/60 px-2 py-0.5 text-xs text-emerald-200">
                  Dataset: {result.dataset_name}
                </span>
              )}
            </div>
            <p className="mt-2 whitespace-pre-wrap text-sm text-slate-200">{result.summary}</p>
          </div>

          {exportStep && (
            <section className="rounded-xl border border-cyan-800/60 bg-cyan-950/20 p-5">
              <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
                <div>
                  <h2 className="text-sm font-semibold text-cyan-200">Training dataset is ready</h2>
                  <p className="mt-1 text-sm text-slate-300">
                    {exportStep.result.dataset_name} · {exportStep.result.frame_count} frames ·{' '}
                    {exportStep.result.duplicates_removed} duplicates removed
                  </p>
                </div>
                <a
                  href={api.datasetDownloadUrl(exportStep.result.dataset_name)}
                  download={`${exportStep.result.dataset_name}.json`}
                  className="inline-flex shrink-0 items-center justify-center gap-2 rounded-lg bg-cyan-700 px-4 py-2 text-sm font-semibold text-white hover:bg-cyan-600"
                >
                  <Download className="h-4 w-4" />
                  Download dataset JSON
                </a>
              </div>
              <p className="mt-3 text-xs text-slate-400">
                The JSON contains the selected frame IDs, metadata, telemetry, and available labels.
                Original image files are kept separately in the project&apos;s data/frames folder.
              </p>
              {trainingFrameIds.length > 0 && (
                <details className="mt-3 text-xs text-slate-300">
                  <summary className="cursor-pointer hover:text-cyan-200">
                    Show the {trainingFrameIds.length} frame IDs included
                  </summary>
                  <ul className="mt-2 grid max-h-40 grid-cols-2 gap-1 overflow-y-auto rounded-lg bg-slate-950/70 p-3 sm:grid-cols-4">
                    {trainingFrameIds.map((frameId) => (
                      <li key={frameId} className="font-mono">{frameId}</li>
                    ))}
                  </ul>
                </details>
              )}
            </section>
          )}

          {/* Step-by-step tool trace */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
            <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-slate-200">
              <Terminal className="h-4 w-4 text-cyan-400" />
              Tool Execution Trace ({result.steps?.length || 0} calls)
            </div>
            <div className="space-y-3">
              {(result.steps || []).map((step, idx) => (
                <div
                  key={idx}
                  className="rounded-lg border border-slate-800 bg-slate-950/80 p-4"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span className="flex h-6 w-6 items-center justify-center rounded-full bg-cyan-950 text-xs font-bold text-cyan-300">
                        {idx + 1}
                      </span>
                      <span className="font-mono text-sm font-semibold text-cyan-300">
                        {step.tool}()
                      </span>
                    </div>
                    <span className="text-[11px] text-slate-500">
                      {new Date(step.timestamp).toLocaleTimeString()}
                    </span>
                  </div>
                  <div className="mt-2 grid grid-cols-1 gap-3 md:grid-cols-2">
                    <div>
                      <div className="text-[11px] uppercase tracking-wider text-slate-500">
                        Arguments
                      </div>
                      <pre className="mt-1 overflow-x-auto rounded bg-slate-900 p-2 text-xs text-slate-300">
                        {JSON.stringify(step.args, null, 2)}
                      </pre>
                    </div>
                    <div>
                      <div className="text-[11px] uppercase tracking-wider text-slate-500">
                        Result
                      </div>
                      <pre className="mt-1 overflow-x-auto rounded bg-slate-900 p-2 text-xs text-emerald-300">
                        {JSON.stringify(step.result, null, 2)}
                      </pre>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
