/**
 * CloudStudio (frontend/src/components/cloud/CloudStudio.tsx)
 * -----------------------------------------------------------
 * Premium hosted voice-cloning + multilingual TTS workspace:
 * voice library · script editor · language-aware model routing · native emotion controls ·
 * live chunk playback while the rest renders · waveform player · history · provider health.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity, AlertTriangle, CheckCircle2, ChevronDown, Clock, Cloud, Gauge, Headphones, History,
  Loader2, Pause, Play, Plus, RefreshCw, Sparkles, Trash2, Wand2, X, Zap,
} from "lucide-react";
import { authedAudioUrl, cloudApi } from "../../services/cloudApi";
import type {
  CloudCatalog, CloudHistoryItem, CloudJob, CloudUsage, CloudVoice,
} from "../../services/cloudApi";
import { WaveformPlayer } from "./WaveformPlayer";
import { VoiceCloneDialog } from "./VoiceCloneDialog";
import { TranscriptDialog } from "./TranscriptDialog";

const ACCENT = "#64CEFB";
const ACTIVE = new Set(["QUEUED", "RUNNING"]);

const SAMPLE_TEXT: Record<string, string> = {
  en: "Welcome to EchoVoice. Every word you hear was generated in the cloud, in a voice cloned from just a few seconds of audio.",
  hi: "इकोवॉइस में आपका स्वागत है। आप जो भी शब्द सुन रहे हैं, वह कुछ ही सेकंड की आवाज़ से क्लोन की गई आवाज़ में बनाया गया है।",
  kn: "ಇಕೋವಾಯ್ಸ್‌ಗೆ ಸ್ವಾಗತ. ನೀವು ಕೇಳುತ್ತಿರುವ ಪ್ರತಿಯೊಂದು ಪದವೂ ಕೆಲವೇ ಸೆಕೆಂಡುಗಳ ಧ್ವನಿಯಿಂದ ಕ್ಲೋನ್ ಮಾಡಿದ ಧ್ವನಿಯಲ್ಲಿ ರಚಿಸಲಾಗಿದೆ.",
  ta: "எக்கோவாய்ஸுக்கு வரவேற்கிறோம். நீங்கள் கேட்கும் ஒவ்வொரு வார்த்தையும் சில விநாடிகள் ஒலியிலிருந்து உருவாக்கப்பட்ட குரலில் உள்ளது.",
  te: "ఎకోవాయిస్‌కు స్వాగతం. మీరు వింటున్న ప్రతి పదం కొన్ని సెకన్ల ఆడియో నుండి క్లోన్ చేసిన గొంతులో తయారైంది.",
  es: "Bienvenido a EchoVoice. Cada palabra que escuchas se generó en la nube con una voz clonada a partir de unos segundos de audio.",
  fr: "Bienvenue sur EchoVoice. Chaque mot que vous entendez a été généré dans le cloud, avec une voix clonée à partir de quelques secondes d'audio.",
  de: "Willkommen bei EchoVoice. Jedes Wort, das du hörst, wurde in der Cloud mit einer aus wenigen Sekunden Audio geklonten Stimme erzeugt.",
  ja: "EchoVoiceへようこそ。今聞こえているすべての言葉は、数秒の音声から複製した声でクラウド上で生成されました。",
  ar: "مرحبًا بك في إيكوفويس. كل كلمة تسمعها تم توليدها في السحابة بصوت مستنسخ من بضع ثوانٍ فقط من الصوت.",
};

function ms(v: number | null | undefined): string {
  if (v == null) return "—";
  return v < 1000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(1)} s`;
}

const HOST_LABEL: Record<string, string> = {
  hf_space: "HF ZeroGPU",
  hf_space_free: "Free community Space",
  fal: "fal.ai",
};

function cls(...c: (string | false | null | undefined)[]) {
  return c.filter(Boolean).join(" ");
}

export function CloudStudio() {
  const [catalog, setCatalog] = useState<CloudCatalog | null>(null);
  const [voices, setVoices] = useState<CloudVoice[]>([]);
  const [history, setHistory] = useState<CloudHistoryItem[]>([]);
  const [usage, setUsage] = useState<CloudUsage | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const [voiceId, setVoiceId] = useState<string>("");
  const [text, setText] = useState(SAMPLE_TEXT.en);
  const [language, setLanguage] = useState("en");
  const [emotion, setEmotion] = useState("neutral");
  const [intensity, setIntensity] = useState(0.6);
  const [speed, setSpeed] = useState(1.0);
  const [pitch, setPitch] = useState(0);
  const [model, setModel] = useState<string>("");
  const [seed, setSeed] = useState(0);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [livePlay, setLivePlay] = useState(true);

  const [job, setJob] = useState<CloudJob | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [genError, setGenError] = useState<string | null>(null);
  const [finalUrl, setFinalUrl] = useState<string | null>(null);
  const [downloadUrl, setDownloadUrl] = useState<string | null>(null);
  const [cloneOpen, setCloneOpen] = useState(false);
  const [refPlaying, setRefPlaying] = useState<string | null>(null);
  // Transcript prompt: "generate" = opened by Generate (offers skip), "edit" = opened from the voice list.
  const [transcriptFor, setTranscriptFor] = useState<{ voiceId: string; mode: "generate" | "edit" } | null>(null);
  const skippedTranscript = useRef<Set<string>>(new Set());
  const [tab, setTab] = useState<"history" | "providers">("history");

  const pollRef = useRef<number | null>(null);
  const liveAudio = useRef<HTMLAudioElement | null>(null);
  const livePlayed = useRef<Set<number>>(new Set());
  const liveQueue = useRef<number[]>([]);
  const refAudio = useRef<HTMLAudioElement | null>(null);

  const language_ = catalog?.languages.find((l) => l.code === language);
  const allowedEmotions = language_?.emotions ?? ["neutral"];
  const voice = voices.find((v) => v.id === voiceId) ?? null;
  const maxChars = catalog?.limits.max_text_chars ?? 5000;
  // True when every model for this language needs the reference transcript (e.g. kn/ta/te → IndicF5).
  const transcriptRequired = !!catalog && !!language_ && language_.models.length > 0 &&
    language_.models.every((m) => catalog.models.find((x) => x.key === m)?.needs_transcript);

  const routeModel = useMemo(() => {
    if (!catalog || !language_) return null;
    const key = model || (emotion !== "neutral"
      ? language_.models.find((m) => catalog.models.find((x) => x.key === m)?.emotions.includes(emotion)) ?? language_.default_model
      : language_.default_model);
    return catalog.models.find((m) => m.key === key) ?? null;
  }, [catalog, language_, model, emotion]);

  // ------------------------------------------------------------------ loading
  const refresh = useCallback(async () => {
    try {
      const [c, v, h, u] = await Promise.all([cloudApi.catalog(), cloudApi.voices(), cloudApi.history(), cloudApi.usage()]);
      setCatalog(c); setVoices(v); setHistory(h); setUsage(u); setLoadError(null);
      setVoiceId((cur) => cur || v.find((x) => x.is_default)?.id || v[0]?.id || "");
    } catch (e) {
      setLoadError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { refresh(); return () => stopPolling(); }, [refresh]);

  useEffect(() => {
    if (!allowedEmotions.includes(emotion)) setEmotion("neutral");
    if (model && language_ && !language_.models.includes(model)) setModel("");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [language, catalog]);

  // ---------------------------------------------------------- live playback
  const playNextLive = useCallback(async () => {
    const el = liveAudio.current;
    if (!el || !el.paused && !el.ended && el.src) return;
    const next = liveQueue.current.shift();
    if (next == null) return;
    const url = job?.chunks[next]?.url;
    if (!url) return;
    el.src = await authedAudioUrl(url);
    el.play().catch(() => {});
  }, [job]);

  useEffect(() => {
    if (!job || !livePlay) return;
    for (const c of job.chunks) {
      if (c.status === "done" && c.url && !livePlayed.current.has(c.index)) {
        livePlayed.current.add(c.index);
        liveQueue.current.push(c.index);
      }
    }
    playNextLive();
  }, [job, livePlay, playNextLive]);

  // ------------------------------------------------------------------ polling
  function stopPolling() {
    if (pollRef.current) window.clearInterval(pollRef.current);
    pollRef.current = null;
  }

  function startPolling(id: string) {
    stopPolling();
    pollRef.current = window.setInterval(async () => {
      try {
        const j = await cloudApi.job(id);
        setJob(j);
        if (!ACTIVE.has(j.status)) {
          stopPolling();
          if (j.status === "COMPLETED" && j.output_url) {
            setFinalUrl(await authedAudioUrl(j.output_url));
            setDownloadUrl(await authedAudioUrl(`${j.output_url}?download=true`));
          }
          if (j.status === "FAILED") setGenError(j.error || "Generation failed");
          cloudApi.history().then(setHistory).catch(() => {});
          cloudApi.usage().then(setUsage).catch(() => {});
          cloudApi.catalog().then(setCatalog).catch(() => {});
        }
      } catch {
        /* transient; keep polling */
      }
    }, 600);
  }

  function updateVoice(v: CloudVoice) {
    setVoices((cur) => cur.map((x) => (x.id === v.id ? v : x)));
  }

  async function generate() {
    if (!voiceId || !text.trim()) return;
    // Prompt for the reference transcript before generating without one.
    if (voice && !voice.transcript && (transcriptRequired || !skippedTranscript.current.has(voice.id))) {
      setTranscriptFor({ voiceId: voice.id, mode: "generate" });
      return;
    }
    await startGeneration();
  }

  async function startGeneration() {
    setSubmitting(true); setGenError(null); setFinalUrl(null); setDownloadUrl(null);
    livePlayed.current = new Set(); liveQueue.current = [];
    if (liveAudio.current) { liveAudio.current.pause(); liveAudio.current.removeAttribute("src"); }
    try {
      const j = await cloudApi.generate({
        voice_id: voiceId, text, language, emotion: emotion === "neutral" ? null : emotion,
        intensity, speed, pitch, seed, model: model || null,
      });
      setJob(j);
      startPolling(j.id);
    } catch (e) {
      setGenError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  }

  async function cancel() {
    if (!job) return;
    try { setJob(await cloudApi.cancel(job.id)); } catch (e) { setGenError((e as Error).message); }
    liveAudio.current?.pause();
  }

  async function toggleReference(v: CloudVoice) {
    const el = refAudio.current;
    if (!el) return;
    if (refPlaying === v.id) { el.pause(); setRefPlaying(null); return; }
    el.src = await authedAudioUrl(`/api/v1/cloud/voices/${v.id}/reference`);
    el.play().then(() => setRefPlaying(v.id)).catch(() => setRefPlaying(null));
  }

  async function deleteVoice(v: CloudVoice) {
    if (!confirm(`Delete "${v.name}"? Its reference audio is wiped from disk. This cannot be undone.`)) return;
    try {
      await cloudApi.deleteVoice(v.id);
      setVoices((cur) => cur.filter((x) => x.id !== v.id));
      if (voiceId === v.id) setVoiceId("");
    } catch (e) { alert((e as Error).message); }
  }

  async function deleteHistory(h: CloudHistoryItem) {
    try { await cloudApi.deleteHistory(h.id); setHistory((cur) => cur.filter((x) => x.id !== h.id)); }
    catch (e) { alert((e as Error).message); }
  }

  const running = !!job && ACTIVE.has(job.status);
  const usagePct = usage ? Math.min(100, (usage.chars_used_today / usage.daily_char_limit) * 100) : 0;
  const anyHostAvailable = catalog?.providers.some((p) => p.available) ?? false;

  // ------------------------------------------------------------------ render
  if (loading) {
    return (
      <div className="mx-auto grid max-w-7xl gap-6 px-4 py-10 lg:grid-cols-[300px_1fr]">
        {[0, 1].map((i) => <div key={i} className="h-[420px] animate-pulse rounded-2xl bg-white/[0.04]" />)}
      </div>
    );
  }

  if (loadError && !catalog) {
    return (
      <div className="mx-auto max-w-lg px-4 py-20 text-center">
        <AlertTriangle className="mx-auto mb-3 text-amber-300" />
        <p className="mb-4 text-slate-300">{loadError}</p>
        <button onClick={() => { setLoading(true); refresh(); }} className="rounded-full bg-white px-5 py-2 text-sm font-semibold text-black">Retry</button>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl px-4 pb-20 pt-8 sm:px-6">
      <audio ref={liveAudio} onEnded={() => playNextLive()} className="hidden" />
      <audio ref={refAudio} onEnded={() => setRefPlaying(null)} className="hidden" />

      {/* Header */}
      <div className="mb-8 flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div>
          <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-cyan-300/20 bg-cyan-300/[0.06] px-3 py-1 text-xs text-cyan-200">
            <Cloud size={13} /> Cloud GPU inference · no local models
          </div>
          <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">Voice Studio</h1>
          <p className="mt-1 text-sm text-slate-400">Clone a voice from seconds of audio and speak {catalog?.languages.length ?? 0} languages with it.</p>
        </div>
        {usage && (
          <div className="w-full max-w-xs rounded-xl border border-white/10 bg-white/[0.03] p-3 text-xs md:w-72">
            <div className="mb-1.5 flex justify-between text-slate-400">
              <span>Today's usage</span>
              <span className="tabular-nums text-slate-200">{usage.chars_used_today.toLocaleString()} / {usage.daily_char_limit.toLocaleString()} chars</span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
              <div className="h-full rounded-full" style={{ width: `${usagePct}%`, background: usagePct > 85 ? "#f87171" : ACCENT }} />
            </div>
            <div className="mt-1.5 flex justify-between text-slate-500">
              <span>{usage.generations_today} generations</span>
              <span>est. ${usage.estimated_cost_usd_today.toFixed(3)}</span>
            </div>
          </div>
        )}
      </div>

      {!anyHostAvailable && catalog && (
        <div className="mb-6 flex gap-3 rounded-xl border border-amber-300/25 bg-amber-300/[0.06] p-4 text-sm text-amber-100" role="status">
          <AlertTriangle size={18} className="mt-0.5 shrink-0" />
          <div>All hosted providers are cooling down (free GPU quota exhausted or outage). Generation resumes automatically when quota refills,
            or add <code className="rounded bg-black/40 px-1">HF_TOKEN</code> / <code className="rounded bg-black/40 px-1">FAL_KEY</code> in <code className="rounded bg-black/40 px-1">backend/.env</code>.</div>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-[300px_minmax(0,1fr)]">
        {/* Voice library */}
        <aside className="h-fit rounded-2xl border border-white/10 bg-white/[0.03] p-4 lg:sticky lg:top-20">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">Your voices</h2>
            <button onClick={() => setCloneOpen(true)} className="flex items-center gap-1.5 rounded-full bg-white px-3 py-1.5 text-xs font-semibold text-black transition hover:bg-cyan-100">
              <Plus size={14} /> Clone
            </button>
          </div>
          {voices.length === 0 ? (
            <button onClick={() => setCloneOpen(true)} className="w-full rounded-xl border border-dashed border-white/15 p-6 text-center text-sm text-slate-400 transition hover:border-cyan-300/40 hover:text-slate-200">
              <Sparkles className="mx-auto mb-2" size={20} />
              Clone your first voice
              <span className="mt-1 block text-xs text-slate-500">Record or upload ~10 seconds</span>
            </button>
          ) : (
            <ul className="space-y-1.5" role="listbox" aria-label="Voices">
              {voices.map((v) => (
                <li key={v.id}>
                  <div
                    role="option" aria-selected={voiceId === v.id} tabIndex={0}
                    onClick={() => setVoiceId(v.id)}
                    onKeyDown={(e) => e.key === "Enter" && setVoiceId(v.id)}
                    className={cls(
                      "group flex cursor-pointer items-center gap-3 rounded-xl border px-3 py-2.5 transition",
                      voiceId === v.id ? "border-cyan-300/50 bg-cyan-300/[0.07]" : "border-transparent hover:bg-white/[0.04]",
                    )}
                  >
                    <button
                      onClick={(e) => { e.stopPropagation(); toggleReference(v); }}
                      className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-gradient-to-br from-cyan-300/80 to-violet-400/80 text-black"
                      aria-label={`Preview ${v.name} reference`}
                    >
                      {refPlaying === v.id ? <Pause size={14} fill="currentColor" /> : <Play size={14} fill="currentColor" className="ml-0.5" />}
                    </button>
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm font-medium">{v.name}</p>
                      <p className="truncate text-[11px] text-slate-500">
                        {v.reference_report ? `${v.reference_report.used_duration_s}s ref` : "legacy profile"}
                        {" · "}
                        <button
                          onClick={(e) => { e.stopPropagation(); setTranscriptFor({ voiceId: v.id, mode: "edit" }); }}
                          className={cls("underline-offset-2 hover:underline", !v.transcript && "text-amber-300/90")}
                          title={v.transcript ?? "Add the words spoken in the reference clip"}
                        >
                          {v.transcript ? (v.transcript_source === "auto" ? "auto transcript" : "transcript") : "add transcript"}
                        </button>
                      </p>
                    </div>
                    <button onClick={(e) => { e.stopPropagation(); deleteVoice(v); }}
                      className="rounded-md p-1.5 text-slate-500 opacity-0 transition hover:bg-red-500/10 hover:text-red-300 group-hover:opacity-100 focus:opacity-100"
                      aria-label={`Delete ${v.name}`}>
                      <Trash2 size={14} />
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
          {voice?.reference_report?.warnings?.length ? (
            <p className="mt-3 rounded-lg bg-amber-300/[0.06] p-2 text-[11px] leading-relaxed text-amber-200/90">{voice.reference_report.warnings.join(" ")}</p>
          ) : null}
        </aside>

        {/* Editor + output */}
        <section className="min-w-0 space-y-6">
          <div className="rounded-2xl border border-white/10 bg-white/[0.03]">
            {/* toolbar */}
            <div className="flex flex-wrap items-center gap-2 border-b border-white/10 p-3">
              <select value={language} onChange={(e) => { const l = e.target.value; setLanguage(l); if (SAMPLE_TEXT[l] && Object.values(SAMPLE_TEXT).includes(text)) setText(SAMPLE_TEXT[l]); }}
                aria-label="Output language"
                className="rounded-lg border border-white/10 bg-black/40 px-3 py-1.5 text-sm outline-none focus:border-cyan-300/60">
                {catalog?.languages.map((l) => <option key={l.code} value={l.code}>{l.name} · {l.native}</option>)}
              </select>
              {routeModel && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-white/10 px-2.5 py-1 text-xs text-slate-300" title={routeModel.strengths}>
                  <Zap size={12} className="text-cyan-300" /> {model ? "" : "Auto · "}{routeModel.name}
                </span>
              )}
              <span className="ml-auto text-xs tabular-nums text-slate-500">{text.length.toLocaleString()} / {maxChars.toLocaleString()}</span>
            </div>

            <textarea
              value={text} onChange={(e) => setText(e.target.value.slice(0, maxChars))}
              rows={7} lang={language} dir={language === "ar" ? "rtl" : "ltr"}
              placeholder="Type or paste the script to speak…"
              className="block w-full resize-y bg-transparent px-5 py-4 text-[17px] leading-relaxed text-slate-100 outline-none placeholder:text-slate-600"
            />

            {/* emotion */}
            <div className="border-t border-white/10 p-4">
              <div className="mb-2 flex items-center justify-between">
                <p className="text-xs font-medium uppercase tracking-wider text-slate-400">Delivery</p>
                {routeModel && <p className="hidden text-[11px] text-slate-500 sm:block">{routeModel.emotion_mechanism}</p>}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {catalog?.emotions.filter((e) => allowedEmotions.includes(e.key)).map((e) => (
                  <button key={e.key} onClick={() => setEmotion(e.key)} title={e.description}
                    className={cls("rounded-full border px-3 py-1.5 text-xs font-medium transition",
                      emotion === e.key ? "border-cyan-300/60 bg-cyan-300/15 text-cyan-100" : "border-white/10 text-slate-300 hover:border-white/25")}>
                    {e.label}
                  </button>
                ))}
              </div>
              {allowedEmotions.length <= 1 && (
                <p className="mt-2 text-[11px] text-slate-500">The model for this language mirrors the emotion of your reference recording — record it in the tone you want.</p>
              )}

              <div className="mt-4 grid gap-4 sm:grid-cols-3">
                <Slider label="Intensity" value={intensity} min={0} max={1} step={0.05} disabled={emotion === "neutral"}
                  display={`${Math.round(intensity * 100)}%`} onChange={setIntensity} />
                <Slider label="Speed" value={speed} min={catalog?.post_processing.speed[0] ?? 0.7} max={catalog?.post_processing.speed[1] ?? 1.4} step={0.05}
                  display={`${speed.toFixed(2)}×`} onChange={setSpeed} hint="post-processing" />
                <Slider label="Pitch" value={pitch} min={catalog?.post_processing.pitch_semitones[0] ?? -4} max={catalog?.post_processing.pitch_semitones[1] ?? 4} step={0.5}
                  display={`${pitch > 0 ? "+" : ""}${pitch} st`} onChange={setPitch} hint="post-processing" />
              </div>

              <button onClick={() => setShowAdvanced((s) => !s)} className="mt-4 flex items-center gap-1 text-xs text-slate-400 hover:text-slate-200">
                <ChevronDown size={14} className={cls("transition", showAdvanced && "rotate-180")} /> Advanced
              </button>
              <AnimatePresence initial={false}>
                {showAdvanced && (
                  <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} className="overflow-hidden">
                    <div className="mt-3 grid gap-3 sm:grid-cols-3">
                      <label className="text-xs text-slate-400">Model
                        <select value={model} onChange={(e) => setModel(e.target.value)}
                          className="mt-1 w-full rounded-lg border border-white/10 bg-black/40 px-2 py-1.5 text-sm text-slate-100 outline-none">
                          <option value="">Auto (best for language & emotion)</option>
                          {catalog?.models.filter((m) => m.languages.includes(language)).map((m) => <option key={m.key} value={m.key}>{m.name}</option>)}
                        </select>
                      </label>
                      <label className="text-xs text-slate-400">Seed (0 = random)
                        <input type="number" min={0} value={seed} onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))}
                          className="mt-1 w-full rounded-lg border border-white/10 bg-black/40 px-2 py-1.5 text-sm text-slate-100 outline-none" />
                      </label>
                      <label className="flex items-center gap-2 self-end pb-2 text-xs text-slate-400">
                        <input type="checkbox" checked={livePlay} onChange={(e) => setLivePlay(e.target.checked)} className="accent-cyan-300" />
                        Play parts as they finish
                      </label>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

            {/* action bar */}
            <div className="flex flex-col gap-3 border-t border-white/10 p-4 sm:flex-row sm:items-center">
              <div className="flex-1 text-xs text-slate-500">
                <p>{voice ? <>Speaking as <span className="text-slate-200">{voice.name}</span></> : "Select or clone a voice to begin."}</p>
                {catalog && !catalog.fal_configured && (
                  <p className="mt-1 text-slate-600">
                    Free tier: runs on free Hugging Face Spaces — usually 30 s–2 min per sentence.
                    Add a <code className="rounded bg-black/40 px-1">FAL_KEY</code> for fast generation.
                  </p>
                )}
              </div>
              {running ? (
                <button onClick={cancel} className="flex items-center justify-center gap-2 rounded-xl border border-white/15 px-5 py-2.5 text-sm font-semibold text-slate-200 hover:bg-white/5">
                  <X size={16} /> Cancel
                </button>
              ) : (
                <button onClick={generate} disabled={!voiceId || !text.trim() || submitting}
                  className="flex items-center justify-center gap-2 rounded-xl px-6 py-2.5 text-sm font-semibold text-black transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-30"
                  style={{ background: `linear-gradient(90deg, ${ACCENT}, #a78bfa)` }}>
                  {submitting ? <Loader2 size={16} className="animate-spin" /> : <Wand2 size={16} />} Generate speech
                </button>
              )}
            </div>
          </div>

          {/* Output */}
          <AnimatePresence>
            {(job || genError) && (
              <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                className="rounded-2xl border border-white/10 bg-white/[0.03] p-5" aria-live="polite">
                {job && (
                  <>
                    <div className="mb-3 flex flex-wrap items-center gap-3">
                      {running ? <Loader2 size={18} className="animate-spin text-cyan-300" />
                        : job.status === "COMPLETED" ? <CheckCircle2 size={18} className="text-emerald-300" />
                        : <AlertTriangle size={18} className="text-amber-300" />}
                      <p className="text-sm font-medium">{job.stage}</p>
                      <div className="ml-auto flex flex-wrap gap-2 text-[11px] text-slate-400">
                        <Metric icon={<Zap size={11} />} label="First audio" value={ms(job.ttfa_ms)} />
                        <Metric icon={<Clock size={11} />} label="Total" value={ms(job.elapsed_ms)} />
                        {job.cost_usd > 0 && <Metric icon={<Gauge size={11} />} label="Cost" value={`$${job.cost_usd.toFixed(4)}`} />}
                      </div>
                    </div>
                    <div className="mb-4 h-1.5 overflow-hidden rounded-full bg-white/10">
                      <motion.div className="h-full rounded-full" style={{ background: `linear-gradient(90deg, ${ACCENT}, #a78bfa)` }}
                        animate={{ width: `${job.progress}%` }} transition={{ ease: "easeOut" }} />
                    </div>
                    {job.chunks.length > 1 && (
                      <div className="mb-4 flex flex-wrap gap-1" aria-label="Parts">
                        {job.chunks.map((c) => (
                          <span key={c.index} title={`${c.text}${c.model ? ` — ${c.model}@${c.provider}${c.cached ? " (cached)" : ""}` : ""}`}
                            className={cls("h-1.5 w-6 rounded-full",
                              c.status === "done" ? "bg-cyan-300" : c.status === "running" ? "animate-pulse bg-violet-400"
                                : c.status === "failed" ? "bg-red-400" : "bg-white/15")} />
                        ))}
                      </div>
                    )}
                    {job.status === "COMPLETED" && finalUrl && (
                      <>
                        <WaveformPlayer url={finalUrl} downloadUrl={downloadUrl} />
                        <div className="mt-3 flex flex-wrap gap-2 text-[11px] text-slate-400">
                          {job.models_used.map((m) => <span key={m} className="rounded-full border border-white/10 px-2 py-0.5">{catalog?.models.find((x) => x.key === m)?.name ?? m}</span>)}
                          {job.providers_used.map((p) => <span key={p} className="rounded-full border border-white/10 px-2 py-0.5">{HOST_LABEL[p] ?? p}</span>)}
                          {job.chunks.some((c) => c.cached) && <span className="rounded-full border border-emerald-300/30 px-2 py-0.5 text-emerald-200">cache hit</span>}
                        </div>
                      </>
                    )}
                    {job.emotion && !job.emotion_applied && job.status === "COMPLETED" && (
                      <p className="mt-3 text-xs text-amber-200/90">The emotion-capable model was unavailable, so a fallback model generated this in a neutral delivery.</p>
                    )}
                  </>
                )}
                {genError && (
                  <div className="mt-2 flex gap-2 rounded-lg border border-red-400/25 bg-red-500/[0.08] p-3 text-sm text-red-200" role="alert">
                    <AlertTriangle size={16} className="mt-0.5 shrink-0" />
                    <span className="break-words">{genError}</span>
                  </div>
                )}
              </motion.div>
            )}
          </AnimatePresence>

          {/* History / providers */}
          <div className="rounded-2xl border border-white/10 bg-white/[0.03]">
            <div className="flex items-center gap-1 border-b border-white/10 p-2">
              {([["history", "History", <History size={14} key="h" />], ["providers", "Models & providers", <Activity size={14} key="p" />]] as const).map(([k, label, icon]) => (
                <button key={k} onClick={() => setTab(k)}
                  className={cls("flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm transition", tab === k ? "bg-white/10 text-white" : "text-slate-400 hover:text-slate-200")}>
                  {icon} {label}
                </button>
              ))}
              <button onClick={refresh} className="ml-auto rounded-lg p-2 text-slate-400 hover:text-white" aria-label="Refresh"><RefreshCw size={14} /></button>
            </div>
            {tab === "history" ? <HistoryList items={history} onDelete={deleteHistory} /> : <ProviderTable catalog={catalog} />}
          </div>
        </section>
      </div>

      <VoiceCloneDialog
        open={cloneOpen}
        languages={catalog?.languages ?? []}
        onClose={() => setCloneOpen(false)}
        onCreated={(v) => { setVoices((cur) => [v, ...cur]); setVoiceId(v.id); }}
      />

      <TranscriptDialog
        voice={transcriptFor ? voices.find((v) => v.id === transcriptFor.voiceId) ?? null : null}
        required={transcriptFor?.mode === "generate" && transcriptRequired}
        onSkip={transcriptFor?.mode === "generate" ? () => {
          skippedTranscript.current.add(transcriptFor.voiceId);
          setTranscriptFor(null);
          startGeneration();
        } : undefined}
        onClose={() => setTranscriptFor(null)}
        onSaved={(v) => {
          updateVoice(v);
          const mode = transcriptFor?.mode;
          setTranscriptFor(null);
          if (mode === "generate") startGeneration();
        }}
      />
    </div>
  );
}

function Slider({ label, value, min, max, step, display, onChange, disabled, hint }: {
  label: string; value: number; min: number; max: number; step: number; display: string;
  onChange: (v: number) => void; disabled?: boolean; hint?: string;
}) {
  return (
    <label className={cls("block text-xs", disabled && "opacity-40")}>
      <span className="mb-1.5 flex justify-between text-slate-400">
        <span>{label}{hint && <span className="ml-1 text-slate-600">· {hint}</span>}</span>
        <span className="tabular-nums text-slate-200">{display}</span>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))} className="w-full accent-cyan-300" />
    </label>
  );
}

function Metric({ icon, label, value }: { icon: ReactNode; label: string; value: string }) {
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-white/10 px-2 py-0.5">
      {icon}{label} <span className="tabular-nums text-slate-200">{value}</span>
    </span>
  );
}

function HistoryList({ items, onDelete }: { items: CloudHistoryItem[]; onDelete: (h: CloudHistoryItem) => void }) {
  const [openId, setOpenId] = useState<string | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  async function open(h: CloudHistoryItem) {
    if (openId === h.id) { setOpenId(null); return; }
    setOpenId(h.id);
    setUrl(h.output_url ? await authedAudioUrl(h.output_url) : null);
  }
  if (!items.length) return <p className="p-6 text-center text-sm text-slate-500">Generations you create appear here.</p>;
  return (
    <ul className="divide-y divide-white/5">
      {items.map((h) => (
        <li key={h.id} className="px-4 py-3">
          <div className="flex items-start gap-3">
            <button onClick={() => open(h)} disabled={!h.output_url}
              className="mt-0.5 grid h-8 w-8 shrink-0 place-items-center rounded-full border border-white/10 text-slate-300 hover:border-cyan-300/50 disabled:opacity-30"
              aria-label="Open player"><Headphones size={14} /></button>
            <div className="min-w-0 flex-1">
              <p className="line-clamp-2 text-sm text-slate-200">{h.text}</p>
              <p className="mt-1 text-[11px] text-slate-500">
                {h.voice_name ?? "deleted voice"} · {h.language}{h.emotion ? ` · ${h.emotion}` : ""} · {h.model ?? "—"}
                {" · "}{h.status === "COMPLETED" ? `${h.audio_seconds ?? 0}s audio · first audio ${ms(h.ttfa_ms)} · total ${ms(h.total_ms)}` : h.status.toLowerCase()}
                {h.cost_usd > 0 ? ` · $${h.cost_usd.toFixed(4)}` : ""}
              </p>
              {h.error && <p className="mt-1 line-clamp-2 text-[11px] text-red-300/80">{h.error}</p>}
            </div>
            <button onClick={() => onDelete(h)} className="rounded-md p-1.5 text-slate-600 hover:text-red-300" aria-label="Delete from history"><Trash2 size={14} /></button>
          </div>
          {openId === h.id && url && <div className="mt-3"><WaveformPlayer url={url} compact height={44} /></div>}
        </li>
      ))}
    </ul>
  );
}

function ProviderTable({ catalog }: { catalog: CloudCatalog | null }) {
  if (!catalog) return null;
  return (
    <div className="overflow-x-auto p-2">
      <table className="w-full min-w-[640px] text-left text-xs">
        <thead className="text-slate-500">
          <tr><th className="p-2 font-medium">Model · host</th><th className="p-2 font-medium">Status</th><th className="p-2 font-medium">Avg latency</th><th className="p-2 font-medium">Runs</th><th className="p-2 font-medium">Price</th></tr>
        </thead>
        <tbody>
          {catalog.providers.map((p) => (
            <tr key={p.id} className="border-t border-white/5 align-top">
              <td className="p-2 text-slate-200">{p.label}</td>
              <td className="p-2">
                <span className={cls("inline-flex items-center gap-1.5", p.available ? "text-emerald-300" : p.configured ? "text-amber-300" : "text-slate-500")}>
                  <span className="h-1.5 w-1.5 rounded-full bg-current" />
                  {p.available ? (p.verified ? "available · verified" : "available") : p.configured ? "cooling down" : "not configured"}
                </span>
                {p.last_error && !p.available && <p className="mt-1 line-clamp-2 max-w-xs text-[10px] text-slate-500">{p.last_error}</p>}
              </td>
              <td className="p-2 tabular-nums text-slate-300">{ms(p.avg_latency_ms)}</td>
              <td className="p-2 tabular-nums text-slate-300">{p.successes}✓ {p.failures}✗</td>
              <td className="p-2 text-slate-300">{p.usd_per_1k_chars ? `$${p.usd_per_1k_chars}/1k chars` : p.free_keyless ? "free · no key" : "free quota"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="p-2 text-[11px] text-slate-500">{catalog.post_processing.note}</p>
    </div>
  );
}
