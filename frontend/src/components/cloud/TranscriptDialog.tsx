/**
 * TranscriptDialog (frontend/src/components/cloud/TranscriptDialog.tsx)
 * ---------------------------------------------------------------------
 * Asks for the exact words spoken in a voice's reference clip. Opens with an automatic
 * cloud-Whisper attempt (unless one just failed); when that fails, the user types it.
 * A transcript lets Qwen3-TTS clone in ICL mode (closer likeness) and is required by IndicF5.
 */

import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertTriangle, FileText, Loader2, Pause, Play, Sparkles, X } from "lucide-react";
import { authedAudioUrl, cloudApi } from "../../services/cloudApi";
import type { CloudVoice } from "../../services/cloudApi";

interface Props {
  voice: CloudVoice | null;
  /** The chosen language can only be generated with a transcript (e.g. Kannada → IndicF5). */
  required?: boolean;
  /** When set, the dialog was opened from Generate and offers "Generate without it". */
  onSkip?: () => void;
  onClose: () => void;
  /** Called with the updated voice after the transcript is saved. */
  onSaved: (v: CloudVoice) => void;
}

export function TranscriptDialog({ voice, required, onSkip, onClose, onSaved }: Props) {
  const [text, setText] = useState("");
  const [autoBusy, setAutoBusy] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [autoFailed, setAutoFailed] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const audio = useRef<HTMLAudioElement | null>(null);
  const typed = useRef(false);
  const open = !!voice;

  async function autoTranscribe(v: CloudVoice) {
    setAutoBusy(true); setAutoFailed(null); setError(null);
    try {
      const updated = await cloudApi.transcribe(v.id);
      if (!typed.current && updated.transcript) setText(updated.transcript);
    } catch (e) {
      setAutoFailed((e as Error).message);
    } finally {
      setAutoBusy(false);
    }
  }

  useEffect(() => {
    if (!voice) return;
    typed.current = false;
    setText(voice.transcript ?? ""); setError(null); setSaving(false);
    setAutoFailed(voice.transcript_error ?? null);
    // Try cloud Whisper first, unless it has already failed for this voice.
    if (!voice.transcript && !voice.transcript_error) autoTranscribe(voice);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [voice?.id]);

  useEffect(() => {
    if (!open) { audio.current?.pause(); setPlaying(false); return; }
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && !saving) onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, saving, onClose]);

  async function togglePlay() {
    if (!voice || !audio.current) return;
    if (playing) { audio.current.pause(); setPlaying(false); return; }
    audio.current.src = await authedAudioUrl(`/api/v1/cloud/voices/${voice.id}/reference`);
    audio.current.play().then(() => setPlaying(true)).catch(() => setPlaying(false));
  }

  async function save() {
    if (!voice || !text.trim()) return;
    setSaving(true); setError(null);
    try {
      onSaved(await cloudApi.setTranscript(voice.id, text.trim()));
    } catch (e) {
      setError((e as Error).message);
      setSaving(false);
    }
  }

  return (
    <AnimatePresence>
      {open && voice && (
        <motion.div
          className="fixed inset-0 z-[60] flex items-end justify-center bg-black/70 p-0 backdrop-blur-sm sm:items-center sm:p-6"
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
          onClick={() => !saving && onClose()}
        >
          <motion.div
            role="dialog" aria-modal="true" aria-labelledby="transcript-title"
            className="max-h-[92vh] w-full max-w-lg overflow-y-auto rounded-t-2xl border border-white/10 bg-[#0a0f1e] p-6 shadow-2xl sm:rounded-2xl"
            initial={{ y: 30, opacity: 0 }} animate={{ y: 0, opacity: 1 }} exit={{ y: 30, opacity: 0 }}
            transition={{ type: "spring", damping: 26, stiffness: 300 }}
            onClick={(e) => e.stopPropagation()}
          >
            <audio ref={audio} onEnded={() => setPlaying(false)} hidden />
            <div className="mb-4 flex items-start justify-between gap-4">
              <div>
                <h2 id="transcript-title" className="flex items-center gap-2 text-lg font-semibold tracking-tight">
                  <FileText size={18} className="text-cyan-300" /> What is said in “{voice.name}”?
                </h2>
                <p className="mt-1 text-sm text-slate-400">
                  {required
                    ? "This language's model needs the exact words of your reference clip."
                    : "With the exact words of your reference clip, the clone sounds noticeably closer to you."}
                </p>
              </div>
              <button onClick={onClose} disabled={saving} className="rounded-full p-2 text-slate-400 hover:bg-white/5 hover:text-white" aria-label="Close">
                <X size={18} />
              </button>
            </div>

            <button onClick={togglePlay}
              className="mb-4 flex w-full items-center gap-3 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2.5 text-left text-sm hover:bg-white/[0.06]">
              <span className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-gradient-to-br from-cyan-300/80 to-violet-400/80 text-black">
                {playing ? <Pause size={13} fill="currentColor" /> : <Play size={13} fill="currentColor" className="ml-0.5" />}
              </span>
              <span className="text-slate-300">Listen to the reference clip{voice.reference_report ? ` (${voice.reference_report.used_duration_s}s)` : ""}</span>
            </button>

            {autoBusy && (
              <div className="mb-3 flex items-center gap-2 rounded-lg border border-cyan-300/20 bg-cyan-300/[0.05] p-3 text-xs text-cyan-100" role="status">
                <Loader2 size={14} className="animate-spin" /> Transcribing with cloud Whisper… you can also type it yourself.
              </div>
            )}
            {!autoBusy && autoFailed && (
              <div className="mb-3 flex gap-2 rounded-lg border border-amber-300/25 bg-amber-300/[0.06] p-3 text-xs text-amber-100" role="alert">
                <AlertTriangle size={14} className="mt-0.5 shrink-0" />
                <div>
                  Automatic transcription failed, so please type what is said.
                  <span className="mt-1 block line-clamp-2 text-amber-200/60">{autoFailed}</span>
                </div>
              </div>
            )}

            <label className="mb-1 block text-xs text-slate-400" htmlFor="ref-transcript">Exact words spoken in the clip</label>
            <textarea id="ref-transcript" value={text} rows={4} maxLength={2000} autoFocus
              onChange={(e) => { typed.current = true; setText(e.target.value); }}
              placeholder="Type exactly what you said in the recording…"
              className="mb-4 w-full resize-none rounded-lg border border-white/10 bg-black/40 px-3 py-2 text-sm outline-none focus:border-cyan-300/60" />

            {error && (
              <div className="mb-4 flex gap-2 rounded-lg border border-red-400/30 bg-red-500/10 p-3 text-sm text-red-200" role="alert">
                <AlertTriangle size={16} className="mt-0.5 shrink-0" /> {error}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-2">
              <button onClick={() => autoTranscribe(voice)} disabled={autoBusy || saving}
                className="flex items-center gap-1.5 rounded-xl border border-white/15 px-3 py-2 text-xs text-slate-300 hover:bg-white/5 disabled:opacity-40">
                <Sparkles size={13} /> {autoFailed ? "Retry auto-transcribe" : "Auto-transcribe"}
              </button>
              <div className="ml-auto flex gap-2">
                {onSkip && !required && (
                  <button onClick={onSkip} disabled={saving}
                    className="rounded-xl px-4 py-2 text-sm text-slate-400 hover:text-white disabled:opacity-40">
                    Generate without it
                  </button>
                )}
                <button onClick={save} disabled={!text.trim() || saving}
                  className="flex items-center gap-2 rounded-xl bg-white px-4 py-2 text-sm font-semibold text-black hover:brightness-95 disabled:opacity-30">
                  {saving && <Loader2 size={14} className="animate-spin" />}
                  {onSkip ? "Save & generate" : "Save transcript"}
                </button>
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
