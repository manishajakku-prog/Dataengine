const API_BASE = import.meta.env.VITE_API_BASE || '/api';

export function mediaUrl(path) {
  if (!path) return '';
  if (path.startsWith('http')) return path;
  return `${API_BASE}${path}`;
}

async function request(path, options = {}) {
  const isFormData = typeof FormData !== 'undefined' && options.body instanceof FormData;
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      ...(isFormData ? {} : { 'Content-Type': 'application/json' }),
      ...(options.headers || {}),
    },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    let detail = text;
    try {
      const parsed = JSON.parse(text);
      detail = parsed.detail || text;
    } catch {
      // ignore JSON parse error
    }
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  listVideoAnalyses: () => request('/video-analysis', { cache: 'no-store' }),
  getVideoAnalysis: (analysisId) =>
    request(`/video-analysis/${encodeURIComponent(analysisId)}`, { cache: 'no-store' }),
  uploadVideo: (file) => {
    const body = new FormData();
    body.append('file', file);
    return request('/video-analysis', { method: 'POST', body });
  },
  getMetrics: () => request('/metrics'),
  triggerIngest: () => request('/ingest', { method: 'POST' }),
  getIngestStatus: () => request('/ingest/status'),
  runFullLoop: (task = 'Build a training set of night-time pedestrian and glare edge cases') =>
    request('/pipeline/run-full-loop', {
      method: 'POST',
      body: JSON.stringify({ task, label_limit: 5, synthetic_max_frames: 5 }),
    }),
  searchFrames: (q, n = 12, timeOfDay = '') => {
    const params = new URLSearchParams({ q, n: String(n) });
    if (timeOfDay) params.set('time_of_day', timeOfDay);
    return request(`/search?${params.toString()}`);
  },
  runAgent: (task) =>
    request('/agent/run', {
      method: 'POST',
      body: JSON.stringify({ task }),
    }),
  runAutolabel: (limit = 15) =>
    request('/autolabel/run', {
      method: 'POST',
      body: JSON.stringify({ limit }),
    }),
  getReviewQueue: (status = 'pending') =>
    request(`/review?status=${encodeURIComponent(status)}`),
  resolveReview: (id, payload) =>
    request(`/review/${id}/resolve`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getDatasets: () => request('/datasets'),
  createDataset: (payload) =>
    request('/datasets', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  datasetDownloadUrl: (name) => `${API_BASE}/datasets/${encodeURIComponent(name)}/download`,
  runSynthetic: (datasetName, maxFrames = 10) =>
    request('/synthetic/run', {
      method: 'POST',
      body: JSON.stringify({ dataset_name: datasetName, max_frames: maxFrames }),
    }),
  getLatestSynthetic: () => request('/synthetic/latest'),
};
