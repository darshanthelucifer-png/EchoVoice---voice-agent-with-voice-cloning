/**
 * Cloud Voice API client (frontend/src/services/cloudApi.ts)
 * ----------------------------------------------------------
 * Typed wrappers for /api/v1/cloud/* — hosted voice cloning + multilingual TTS.
 * Provider API keys never reach the browser; only the user's session token is sent.
 */

import { API_BASE, getValidAuthToken } from "./api";

export const API_ORIGIN = API_BASE.replace(/\/api\/v1\/?$/, "");

export interface CloudLanguage {
  code: string;
  name: string;
  native: string;
  default_model: string | null;
  models: string[];
  emotions: string[];
}

export interface CloudEmotion {
  key: string;
  label: string;
  description: string;
}

export interface CloudModel {
  key: string;
  name: string;
  family: string;
  languages: string[];
  emotions: string[];
  emotion_mechanism: string;
  needs_transcript: boolean;
  strengths: string;
  license: string;
}

export interface CloudProviderStatus {
  id: string;
  model: string;
  provider: "fal" | "hf_space" | string;
  label: string;
  configured: boolean;
  available: boolean;
  reason: string | null;
  usd_per_1k_chars: number;
  verified: boolean;
  successes: number;
  failures: number;
  avg_latency_ms: number | null;
  last_error: string | null;
  cooling_down: boolean;
  cooldown_remaining_s: number;
  space?: string | null;
  free_keyless?: boolean;
}

export interface CloudCatalog {
  languages: CloudLanguage[];
  emotions: CloudEmotion[];
  models: CloudModel[];
  providers: CloudProviderStatus[];
  post_processing: { speed: [number, number]; pitch_semitones: [number, number]; note: string };
  limits: { max_text_chars: number; daily_char_limit: number };
  fal_configured: boolean;
  hf_token_configured: boolean;
}

export interface ReferenceReport {
  original_duration_s: number;
  speech_duration_s: number;
  used_duration_s: number;
  snr_estimate_db: number;
  clipping_ratio: number;
  trimmed: boolean;
  warnings: string[];
}

export interface CloudVoice {
  id: string;
  name: string;
  description?: string | null;
  is_default: boolean;
  consent_given: boolean;
  consent_timestamp: string | null;
  created_at: string | null;
  cloud_ready: boolean;
  reference_language: string;
  transcript: string | null;
  transcript_source: "user" | "auto" | null;
  transcript_error: string | null;
  reference_report: ReferenceReport | null;
}

export interface CloudChunk {
  index: number;
  text: string;
  status: "pending" | "running" | "done" | "failed" | "cancelled";
  url: string | null;
  duration_s: number | null;
  provider: string | null;
  model: string | null;
  cached: boolean;
  latency_ms: number | null;
}

export interface CloudAttempt {
  provider_id: string;
  ok: boolean;
  ms: number;
  error: string | null;
}

export interface CloudJob {
  id: string;
  status: "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED" | "CANCELLED";
  stage: string;
  progress: number;
  voice_id: string;
  voice_name: string;
  text: string;
  language: string;
  emotion: string | null;
  emotion_applied: boolean;
  speed: number;
  pitch: number;
  chunks: CloudChunk[];
  output_url: string | null;
  error: string | null;
  cost_usd: number;
  ttfa_ms: number | null;
  elapsed_ms: number;
  attempts: CloudAttempt[];
  models_used: string[];
  providers_used: string[];
}

export interface CloudHistoryItem {
  id: string;
  status: string;
  text: string;
  char_count: number;
  voice_id: string | null;
  voice_name: string | null;
  language: string;
  emotion: string | null;
  emotion_applied: boolean | null;
  model: string | null;
  provider: string | null;
  ttfa_ms: number | null;
  total_ms: number | null;
  audio_seconds: number | null;
  cost_usd: number;
  chunks_cached: number;
  chunks_total: number;
  error: string | null;
  created_at: string | null;
  output_url: string | null;
}

export interface CloudUsage {
  chars_used_today: number;
  daily_char_limit: number;
  chars_remaining: number;
  generations_today: number;
  estimated_cost_usd_today: number;
  by_route: { provider: string; model: string; generations: number; avg_ttfa_ms: number; avg_total_ms: number; audio_seconds: number }[];
}

export interface GenerateParams {
  voice_id: string;
  text: string;
  language: string;
  emotion?: string | null;
  intensity?: number;
  speed?: number;
  pitch?: number;
  seed?: number;
  model?: string | null;
}

async function request<T>(path: string, init: RequestInit = {}, auth = true): Promise<T> {
  const headers = new Headers(init.headers);
  if (auth) headers.set("Authorization", `Bearer ${await getValidAuthToken()}`);
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  } catch {
    throw new Error("Cannot reach the EchoVoice API. Is the backend running on port 8000?");
  }
  const json = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = (json && (json.detail || json.message)) || `Request failed (${res.status})`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return json.data as T;
}

export { request as apiRequest };

/** Appends the session token so <audio>/wavesurfer can stream protected audio. */
export async function authedAudioUrl(path: string): Promise<string> {
  const token = await getValidAuthToken();
  const sep = path.includes("?") ? "&" : "?";
  return `${API_ORIGIN}${path}${sep}token=${encodeURIComponent(token)}`;
}

export const cloudApi = {
  catalog: () => request<CloudCatalog>("/cloud/catalog", {}, false),
  voices: () => request<CloudVoice[]>("/cloud/voices"),
  createVoice: (fd: FormData) => request<CloudVoice>("/cloud/voices", { method: "POST", body: fd }),
  deleteVoice: (id: string) => request<null>(`/cloud/voices/${id}`, { method: "DELETE" }),
  setTranscript: (id: string, transcript: string) =>
    request<CloudVoice>(`/cloud/voices/${id}/transcript`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transcript }),
    }),
  transcribe: (id: string) => request<CloudVoice>(`/cloud/voices/${id}/transcribe`, { method: "POST" }),
  generate: (p: GenerateParams) =>
    request<CloudJob>("/cloud/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(p),
    }),
  job: (id: string) => request<CloudJob>(`/cloud/jobs/${id}`),
  cancel: (id: string) => request<CloudJob>(`/cloud/jobs/${id}/cancel`, { method: "POST" }),
  history: (limit = 30) => request<CloudHistoryItem[]>(`/cloud/history?limit=${limit}`),
  deleteHistory: (id: string) => request<null>(`/cloud/history/${id}`, { method: "DELETE" }),
  usage: () => request<CloudUsage>("/cloud/usage"),
};

// -------------------------------------------------------------------------
// Browser audio helpers: recordings are converted to 16-bit mono WAV so the
// backend can decode them without ffmpeg.
// -------------------------------------------------------------------------

export async function blobToWav(blob: Blob): Promise<Blob> {
  const buf = await blob.arrayBuffer();
  const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new Ctx();
  try {
    const audio = await ctx.decodeAudioData(buf.slice(0));
    const n = audio.length;
    const mono = new Float32Array(n);
    for (let c = 0; c < audio.numberOfChannels; c++) {
      const d = audio.getChannelData(c);
      for (let i = 0; i < n; i++) mono[i] += d[i] / audio.numberOfChannels;
    }
    return encodeWav(mono, audio.sampleRate);
  } finally {
    ctx.close();
  }
}

function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const w = (o: number, s: string) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVE");
  w(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  w(36, "data"); view.setUint32(40, samples.length * 2, true);
  let o = 44;
  for (let i = 0; i < samples.length; i++, o += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([view], { type: "audio/wav" });
}
