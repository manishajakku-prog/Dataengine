import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Download, Info, Route, Upload, Video } from 'lucide-react';
import { api, mediaUrl } from '../api';

const RISK_STYLES = {
  high: 'border-rose-700 bg-rose-950/50 text-rose-200',
  medium: 'border-amber-700 bg-amber-950/50 text-amber-200',
  low: 'border-emerald-800 bg-emerald-950/40 text-emerald-200',
  unknown: 'border-slate-700 bg-slate-900 text-slate-300',
};

function formatTime(seconds) {
  return `${Number(seconds || 0).toFixed(2)}s`;
}

export default function VideoAnalysisPage() {
  const [analyses, setAnalyses] = useState([]);
  const [result, setResult] = useState(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState('');
  const videoRef = useRef(null);

  const currentFrame = result?.frames?.[frameIndex] || null;
  const predictedPaths = currentFrame?.risk?.predicted_paths || [];
  const firstProjectedFrameIndex = useMemo(
    () => result?.frames?.findIndex((frame) =>
      (frame.risk?.predicted_paths || []).some((path) => path.status === 'available')
    ) ?? -1,
    [result]
  );
  const firstWarningFrameIndex = useMemo(
    () => result?.frames?.findIndex((frame) => frame.risk?.warning) ?? -1,
    [result]
  );
  const trackById = useMemo(
    () => new Map((result?.tracks || []).map((track) => [track.track_id, track])),
    [result]
  );

  const loadAnalysis = async (analysisId) => {
    const data = await api.getVideoAnalysis(analysisId);
    setResult(data);
    setFrameIndex(0);
    setError('');
  };

  useEffect(() => {
    const init = async () => {
      try {
        const response = await api.listVideoAnalyses();
        setAnalyses(response.analyses || []);
        if (response.analyses?.length) await loadAnalysis(response.analyses[0].analysis_id);
      } catch (err) {
        setError(err.message);
      }
    };
    init();
  }, []);

  useEffect(() => {
    const startIndex =
      firstWarningFrameIndex >= 0
        ? firstWarningFrameIndex
        : firstProjectedFrameIndex >= 0
          ? firstProjectedFrameIndex
          : 0;
    setFrameIndex(startIndex);
  }, [firstProjectedFrameIndex, firstWarningFrameIndex]);

  const handleUpload = async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    const file = form.elements.video.files?.[0];
    if (!file) return;
    setError('');
    setUploading(true);
    try {
      const data = await api.uploadVideo(file);
      setResult(data);
      setFrameIndex(0);
      const response = await api.listVideoAnalyses();
      setAnalyses(response.analyses || []);
      form.reset();
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleTimeUpdate = () => {
    if (!videoRef.current || !result) return;
    const time = videoRef.current.currentTime;
    let nearest = 0;
    for (let index = 1; index < result.frames.length; index += 1) {
      if (
        Math.abs(result.frames[index].timestamp_seconds - time) <
        Math.abs(result.frames[nearest].timestamp_seconds - time)
      ) {
        nearest = index;
      } else if (result.frames[index].timestamp_seconds > time) {
        break;
      }
    }
    setFrameIndex(nearest);
  };

  const jumpToWarning = (event) => {
    if (videoRef.current) {
      videoRef.current.currentTime = event.timestamp_seconds;
      videoRef.current.play().catch(() => {});
    }
  };

  const frameTracks = useMemo(() => {
    if (!result || !currentFrame) return [];
    const visibleIds = new Set(currentFrame.detections.map((detection) => detection.track_id));
    return [...visibleIds]
      .map((trackId) => trackById.get(trackId))
      .filter(Boolean)
      .map((track) => ({
        ...track,
        points: track.observations
          .filter((point) => point.frame_index <= currentFrame.frame_index)
          .slice(-20)
          .map((point) => `${point.center[0]},${point.center[1]}`)
          .join(' '),
      }));
  }, [currentFrame, result, trackById]);

  const handleVideoLoaded = () => {
    if (!videoRef.current || !result) return;
    const startIndex =
      firstWarningFrameIndex >= 0
        ? firstWarningFrameIndex
        : firstProjectedFrameIndex >= 0
          ? firstProjectedFrameIndex
          : 0;
    setFrameIndex(startIndex);
    videoRef.current.currentTime = result.frames[startIndex]?.timestamp_seconds || 0;
  };

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-slate-100">Offline Driving Video Analysis</h1>
        <p className="mt-1 text-sm text-slate-400">
          Experimental frame-by-frame object tracking, image-space path candidates, and risk estimates.
          Uploaded video is processed and stored locally by this backend.
        </p>
      </header>

      <div className="rounded-xl border border-amber-800/70 bg-amber-950/30 p-4 text-sm text-amber-100">
        <div className="flex items-start gap-2">
          <Info className="mt-0.5 h-4 w-4 shrink-0" />
          <p>
            Offline demonstration only — no vehicle connection or steering/braking control. A warning
            is a risk estimate, not a prediction that a crash will happen. Image pixels do not provide
            calibrated distance, depth, ego speed, or time-to-collision. The detector checkpoint is
            experimental and may use pseudo-labels; this is not safety-certified.
          </p>
        </div>
      </div>

      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
        <form onSubmit={handleUpload} className="flex flex-col gap-3 md:flex-row md:items-end">
          <label className="flex-1 text-sm text-slate-300">
            Upload a recorded video (.mp4, .mov, .avi, .mkv)
            <input
              name="video"
              type="file"
              accept=".mp4,.mov,.avi,.mkv,video/mp4,video/quicktime,video/x-msvideo,video/x-matroska"
              required
              className="mt-2 block w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-300 file:mr-3 file:rounded-md file:border-0 file:bg-cyan-700 file:px-3 file:py-1.5 file:text-white"
            />
          </label>
          <button
            type="submit"
            disabled={uploading}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-cyan-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
          >
            <Upload className="h-4 w-4" />
            {uploading ? 'Analyzing locally…' : 'Analyze video'}
          </button>
        </form>
        <p className="mt-2 text-xs text-slate-500">
          Backend limits: 150 MB and 120 seconds by default; configure with VIDEO_MAX_UPLOAD_MB
          and VIDEO_MAX_DURATION_SECONDS. Browser upload stays on this application’s backend.
        </p>
        {error && (
          <div className="mt-3 rounded-lg border border-rose-800/60 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        )}
      </section>

      {analyses.length > 0 && (
        <label className="flex max-w-xl flex-col gap-2 text-xs font-medium uppercase tracking-wide text-slate-400">
          Saved local analyses
          <select
            value={result?.analysis_id || ''}
            onChange={(event) => loadAnalysis(event.target.value).catch((err) => setError(err.message))}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm normal-case text-slate-200"
          >
            {analyses.map((analysis) => (
              <option key={analysis.analysis_id} value={analysis.analysis_id}>
                {analysis.filename} — {new Date(analysis.created_at).toLocaleString()}
              </option>
            ))}
          </select>
        </label>
      )}

      {result && currentFrame && (
        <>
          <div className="grid gap-5 xl:grid-cols-[minmax(0,1.7fr)_minmax(280px,0.8fr)]">
            <section className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div
                className="relative mx-auto max-h-[70vh] w-full overflow-hidden bg-black"
                style={{ aspectRatio: `${result.frame_width} / ${result.frame_height}` }}
              >
                <video
                  ref={videoRef}
                  src={mediaUrl(result.video_url)}
                  controls
                  onTimeUpdate={handleTimeUpdate}
                  onLoadedMetadata={handleVideoLoaded}
                  className="absolute inset-0 h-full w-full object-contain"
                />
                {currentFrame.risk.warning && (
                  <div
                    role="alert"
                    className="absolute left-3 right-3 top-3 z-20 flex items-center justify-center gap-2 rounded-lg border border-rose-400 bg-rose-950/95 px-4 py-3 text-center text-sm font-bold text-rose-100 shadow-xl"
                  >
                    <AlertTriangle className="h-5 w-5 shrink-0" />
                    RISK WARNING — projected path overlap
                    {currentFrame.risk.conflicts?.length
                      ? ` in about ${formatTime(
                          Math.min(...currentFrame.risk.conflicts.map((item) => item.seconds_ahead))
                        )}`
                      : ''}
                  </div>
                )}
                <svg
                  viewBox={`0 0 ${result.frame_width} ${result.frame_height}`}
                  preserveAspectRatio="none"
                  className="pointer-events-none absolute inset-0 h-full w-full"
                  aria-label="Detection and candidate path overlay"
                >
                  {frameTracks.map(
                    (track) =>
                      track.points && (
                        <polyline
                          key={track.track_id}
                          points={track.points}
                          fill="none"
                          stroke="#fbbf24"
                          strokeWidth={Math.max(2, result.frame_width / 500)}
                          opacity="0.8"
                        />
                      )
                  )}
                  {currentFrame.candidate_path.status === 'available' && (
                    <>
                      <polyline
                        points={currentFrame.candidate_path.left_boundary
                          .map((point) => `${point.x},${point.y}`)
                          .join(' ')}
                        fill="none"
                        stroke="#38bdf8"
                        strokeWidth={Math.max(2, result.frame_width / 400)}
                        strokeDasharray="12 8"
                      />
                      <polyline
                        points={currentFrame.candidate_path.right_boundary
                          .map((point) => `${point.x},${point.y}`)
                          .join(' ')}
                        fill="none"
                        stroke="#38bdf8"
                        strokeWidth={Math.max(2, result.frame_width / 400)}
                        strokeDasharray="12 8"
                      />
                      <polyline
                        points={currentFrame.candidate_path.points
                          .map((point) => `${point.x},${point.y}`)
                          .join(' ')}
                        fill="none"
                        stroke="#34d399"
                        strokeWidth={Math.max(3, result.frame_width / 300)}
                      />
                    </>
                  )}
                  {predictedPaths
                    .filter((path) => path.status === 'available' && path.points.length > 1)
                    .map((path) => {
                      const endpoint = path.points[path.points.length - 1];
                      return (
                        <g key={`prediction-${path.track_id}`}>
                          <polyline
                            points={path.points.map((point) => `${point.x},${point.y}`).join(' ')}
                            fill="none"
                            stroke="#c084fc"
                            strokeWidth={Math.max(3, result.frame_width / 400)}
                            strokeDasharray="10 8"
                          />
                          <circle
                            cx={endpoint.x}
                            cy={endpoint.y}
                            r={Math.max(5, result.frame_width / 160)}
                            fill="#c084fc"
                          />
                        </g>
                      );
                    })}
                  {currentFrame.detections.map((detection) => {
                    const [x1, y1, x2, y2] = detection.bbox;
                    return (
                      <g key={`${detection.track_id}-${currentFrame.frame_index}`}>
                        <rect
                          x={x1}
                          y={y1}
                          width={x2 - x1}
                          height={y2 - y1}
                          fill="none"
                          stroke="#fb7185"
                          strokeWidth={Math.max(2, result.frame_width / 500)}
                        />
                        <text
                          x={x1}
                          y={Math.max(18, y1 - 5)}
                          fill="white"
                          fontSize={Math.max(16, result.frame_width / 60)}
                          stroke="#0f172a"
                          strokeWidth="3"
                          paintOrder="stroke"
                        >
                          {detection.class_name} {detection.track_id}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                <span>
                  Frame {currentFrame.frame_index + 1}/{result.frame_count} ·{' '}
                  {formatTime(currentFrame.timestamp_seconds)} · {result.fps} fps
                </span>
                <span className="flex flex-wrap gap-3">
                  <span className="text-rose-300">Boxes: detections</span>
                  <span className="text-amber-300">Trail: observed track</span>
                  <span className="text-purple-300">Dashed: projected object path</span>
                  <span className="text-emerald-300">Green: candidate ego path</span>
                </span>
              </div>
            </section>

            <aside className="space-y-4">
              <div className={`rounded-xl border p-4 ${RISK_STYLES[currentFrame.risk.level] || RISK_STYLES.unknown}`}>
                <div className="flex items-center gap-2 text-sm font-semibold uppercase">
                  {currentFrame.risk.warning ? (
                    <AlertTriangle className="h-4 w-4" />
                  ) : (
                    <Route className="h-4 w-4" />
                  )}
                  {currentFrame.risk.level} risk estimate
                </div>
                <div className="mt-3 flex items-baseline gap-2">
                  <span className="text-xs text-slate-400">Image-space heuristic</span>
                  <strong className="text-xl">
                    {currentFrame.risk.risk_score == null
                      ? 'Unavailable'
                      : `${currentFrame.risk.risk_score}/100`}
                  </strong>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  Not a crash probability or calibrated safety score. 0 means no observed image-space
                  overlap; missing evidence is shown as unavailable.
                </p>
                {currentFrame.risk.warning && (
                  <p role="status" className="mt-3 rounded-md bg-rose-950/60 px-3 py-2 text-sm font-bold text-rose-200">
                    WARNING — projected image-space path overlap
                    {currentFrame.risk.conflicts?.length
                      ? ` in about ${formatTime(
                          Math.min(...currentFrame.risk.conflicts.map((item) => item.seconds_ahead))
                        )}`
                      : ''}
                  </p>
                )}
                <ul className="mt-3 list-disc space-y-1 pl-5 text-xs">
                  {currentFrame.risk.reasons.map((reason) => <li key={reason}>{reason}</li>)}
                </ul>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <h2 className="text-sm font-semibold text-slate-200">Candidate ego path geometry</h2>
                <p className="mt-2 text-xs text-slate-400">
                  {currentFrame.candidate_path.status === 'available'
                    ? `Image-space lane/road boundary estimate · confidence ${currentFrame.candidate_path.confidence}`
                    : currentFrame.candidate_path.reason}
                </p>
                <p className="mt-2 text-[11px] text-slate-500">
                  No path is shown when both corridor boundaries cannot be supported by this frame.
                </p>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <h2 className="text-sm font-semibold text-slate-200">
                  Projected object paths (up to 2 s)
                </h2>
                <p className="mt-2 text-xs text-slate-400">
                  Dashed violet lines extrapolate recent pixel motion; they are not calibrated physical trajectories.
                  Projections need at least two observations, so they may be unavailable on the first frame.
                </p>
                <ul className="mt-3 space-y-2 text-xs">
                  {predictedPaths.length ? predictedPaths.map((path) => (
                    <li key={path.track_id} className="flex items-start justify-between gap-2">
                      <span className="text-slate-300">{path.class_name} · {path.track_id}</span>
                      <span className={path.status === 'available' ? 'text-purple-300' : 'text-slate-500'}>
                        {path.status === 'available'
                          ? `${path.horizon_seconds}s projected`
                          : 'motion unavailable (needs 2+ frames)'}
                      </span>
                    </li>
                  )) : (
                    <li className="text-slate-500">No supported tracked objects to project.</li>
                  )}
                </ul>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-slate-200">Warning timestamps</h2>
                  <span className="text-xs text-slate-500">{result.warning_events.length} events</span>
                </div>
                {result.warning_events.length ? (
                  <ul className="mt-3 max-h-44 space-y-2 overflow-y-auto">
                    {result.warning_events.map((warning, index) => (
                      <li key={`${warning.frame_index}-${index}`}>
                        <button
                          type="button"
                          onClick={() => jumpToWarning(warning)}
                          className="flex w-full items-center justify-between rounded-md bg-slate-950 px-3 py-2 text-left text-xs hover:bg-slate-800"
                        >
                          <span className="font-mono text-amber-300">{formatTime(warning.timestamp_seconds)}</span>
                          <span className="text-slate-400">{warning.level} · {warning.track_ids.join(', ')}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">No projected path conflicts were flagged.</p>
                )}
              </div>

              <a
                href={mediaUrl(result.export_url)}
                className="inline-flex w-full items-center justify-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm font-semibold text-slate-200 hover:bg-slate-800"
              >
                <Download className="h-4 w-4" />
                Export analysis JSON
              </a>
            </aside>
          </div>

          <section className="grid gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                <Video className="h-4 w-4 text-cyan-400" /> Video and detector
              </h2>
              <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
                <dt className="text-slate-500">File</dt><dd className="truncate text-slate-300">{result.filename}</dd>
                <dt className="text-slate-500">Duration</dt><dd className="text-slate-300">{result.duration_seconds}s</dd>
                <dt className="text-slate-500">Checkpoint</dt><dd className="break-all font-mono text-slate-300">{result.model_checkpoint}</dd>
                <dt className="text-slate-500">Tracks</dt><dd className="text-slate-300">{result.tracks.length}</dd>
              </dl>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <h2 className="text-sm font-semibold text-slate-200">Tracked objects in selected frame</h2>
              <div className="mt-3 flex flex-wrap gap-2">
                {currentFrame.detections.length ? currentFrame.detections.map((detection) => (
                  <span
                    key={detection.track_id}
                    className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-300"
                  >
                    {detection.class_name} · {detection.track_id} · {Math.round(detection.confidence * 100)}%
                  </span>
                )) : <span className="text-xs text-slate-500">No supported detections.</span>}
              </div>
            </div>
          </section>
        </>
      )}

      {!result && !analyses.length && !uploading && (
        <div className="rounded-xl border border-dashed border-slate-700 p-8 text-center text-sm text-slate-400">
          <Video className="mx-auto mb-2 h-6 w-6 text-slate-500" />
          Upload a local recorded video to create the first analysis.
        </div>
      )}
    </div>
  );
}
