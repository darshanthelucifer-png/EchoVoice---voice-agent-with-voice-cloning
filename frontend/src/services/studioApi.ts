/**
 * Studio API client (frontend/src/services/studioApi.ts)
 * Ready-made Indian voices + cloud Song Studio. Jobs are async: start -> poll job -> play files.
 */

import { apiRequest } from "./cloudApi";

export interface PresetVoice {
  id: string;
  name: string;
  language: string;
  gender: "female" | "male";
  engine: "parler" | "mithi" | "alpa";
  speaker: string;
  style: string;
  keyless: boolean;
}

export interface IndicLanguage {
  code: string;
  name: string;
  native: string;
  sample: string;
  voices: PresetVoice[];
}

export interface EngineHealth {
  ok: number;
  fail: number;
  last_error: string | null;
  cooling_down: boolean;
  cooldown_s: number;
  last_latency_ms: number | null;
  label?: string;
}

export interface IndicCatalog {
  languages: IndicLanguage[];
  engines: Record<string, { label: string; health: EngineHealth }>;
  hf_token_configured: boolean;
}

export interface SongCatalog {
  styles: { key: string; label: string; tags: string }[];
  languages: { code: string; name: string }[];
  chant_meters: string[];
  engines: Record<string, EngineHealth>;
  hf_token_configured: boolean;
}

export interface StudioJob {
  id: string;
  kind: "indic_tts" | "song" | "compose" | "sing" | "cover" | "chant" | "remix";
  title: string;
  params: Record<string, unknown>;
  status: "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED" | "CANCELLED";
  stage: string;
  progress: number;
  files: Record<string, string>;
  chunks: { index: number; text: string; status: string; url?: string; duration_s?: number; engine?: string;
    voice_used_name?: string; fallback?: boolean }[];
  meta: Record<string, unknown> & {
    errors?: { engine: string; error: string; quota: boolean }[];
    engine_label?: string; fallback_note?: string; duration_s?: number; lyrics?: string; tags?: string; title?: string;
  };
  error: string | null;
  quota_hit: boolean;
  created_at: number;
  ttfa_ms: number | null;
  elapsed_ms: number;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const studioApi = {
  indicCatalog: () => apiRequest<IndicCatalog>("/studio/indic/catalog", {}, false),
  indicGenerate: (p: { voice_id: string; text: string; speed: number; pitch: number; expressive: number }) =>
    apiRequest<StudioJob>("/studio/indic/generate", json(p)),

  songCatalog: () => apiRequest<SongCatalog>("/studio/song/catalog", {}, false),
  createSong: (p: { style: string; custom_tags: string; lyrics: string; language: string; duration: number;
    seed: number; instrumental: boolean; allow_cpu: boolean }) => apiRequest<StudioJob>("/studio/song/create", json(p)),
  compose: (p: { description: string; duration: number; seed: number }) =>
    apiRequest<StudioJob>("/studio/song/compose", json(p)),
  sing: (p: { voice_id: string; lyrics: string; language: string; instruct: string; speed: number;
    backing_style: string | null; duration: number; vocal_db: number; backing_db: number }) =>
    apiRequest<StudioJob>("/studio/song/sing", json(p)),
  cover: (fd: FormData) => apiRequest<StudioJob>("/studio/song/cover", { method: "POST", body: fd }),
  chant: (p: { text: string; meter: string; seed: number }) => apiRequest<StudioJob>("/studio/song/chant", json(p)),
  remix: (p: { job_id: string; vocal_db: number; backing_db: number; semitones: number }) =>
    apiRequest<StudioJob>("/studio/song/remix", json(p)),

  job: (id: string) => apiRequest<StudioJob>(`/studio/jobs/${id}`),
  cancel: (id: string) => apiRequest<StudioJob>(`/studio/jobs/${id}/cancel`, { method: "POST" }),
  remove: (id: string) => apiRequest<null>(`/studio/jobs/${id}`, { method: "DELETE" }),
  history: (kinds: string[], limit = 30) =>
    apiRequest<StudioJob[]>(`/studio/history?limit=${limit}${kinds.map((k) => `&kind=${k}`).join("")}`),
};

export const isActive = (j: StudioJob) => j.status === "QUEUED" || j.status === "RUNNING";
