/**
 * VoiceCloneDialog (frontend/src/components/cloud/VoiceCloneDialog.tsx)
 * Record or upload a reference clip, preview it, add a transcript, confirm consent, create a voice.
 */

import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertTriangle, CheckCircle2, Loader2, Mic, Square, Upload, X } from "lucide-react";
import { blobToWav, cloudApi } from "../../services/cloudApi";
import type { CloudLanguage, CloudVoice } from "../../services/cloudApi";

const SCRIPTS: Record<string, string> = {
  en: "The quick morning light spilled across the river. I took a deep breath, smiled, and started the story I had waited all week to tell.",
  hi: "सुबह की हल्की धूप नदी पर फैल रही थी। मैंने गहरी साँस ली, मुस्कुराया, और वह कहानी शुरू की जो मैं पूरे हफ़्ते सुनाना चाहता था।",
  kn: "ಬೆಳಗಿನ ಬೆಳಕು ನದಿಯ ಮೇಲೆ ಹರಡಿತ್ತು. ನಾನು ಆಳವಾಗಿ ಉಸಿರೆಳೆದು, ನಗುತ್ತಾ, ಕಥೆಯನ್ನು ಹೇಳಲು ಆರಂಭಿಸಿದೆ.",
  ta: "காலை வெளிச்சம் ஆற்றின் மேல் பரவியது. நான் ஆழ்ந்து மூச்சு விட்டு, புன்னகைத்து, கதையைச் சொல்லத் தொடங்கினேன்.",
  te: "ఉదయపు వెలుగు నది మీద పరుచుకుంది. నేను లోతుగా శ్వాస తీసుకుని, నవ్వుతూ, కథ చెప్పడం మొదలుపెట్టాను.",
  es: "La luz de la mañana se extendía sobre el río. Respiré hondo, sonreí y empecé la historia que llevaba toda la semana esperando contar.",
  fr: "La lumière du matin s'étendait sur la rivière. J'ai pris une grande inspiration, j'ai souri et j'ai commencé l'histoire que j'attendais de raconter.",
  de: "Das Morgenlicht breitete sich über den Fluss aus. Ich atmete tief ein, lächelte und begann die Geschichte, auf die ich die ganze Woche gewartet hatte.",
};

interface Props {
  open: boolean;
  languages: CloudLanguage[];
  onClose: () => void;
  onCreated: (v: CloudVoice) => void;
}

type Mode = "record" | "upload";

export function VoiceCloneDialog({ open, languages, onClose, onCreated }: Props) {
  const [mode, setMode] = useState<Mode>("record");
  const [name, setName] = useState("");
  const [refLang, setRefLang] = useState("en");
  const [transcript, setTranscript] = useState("");
  const [consent, setConsent] = useState(false);
  const [blob, setBlob] = useState<Blob | null>(null);
  const [fileName, setFileName] = useState("recording.wav");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [level, setLevel] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [readScript, setReadScript] = useState(true);

  const recRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const rafRef = useRef<number | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);

  const script = SCRIPTS[refLang] ?? SCRIPTS.en;

  useEffect(() => {
    if (!open) return;
    setError(null);
    return () => stopStream();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  useEffect(() => () => { if (previewUrl) URL.revokeObjectURL(previewUrl); }, [previewUrl]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && !busy && !recording) onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, busy, recording, onClose]);

  function reset() {
    stopStream();
    setBlob(null); setPreviewUrl(null); setSeconds(0); setName(""); setTranscript("");
    setConsent(false); setError(null); setBusy(false);
  }

  function stopStream() {
    if (timerRef.current) window.clearInterval(timerRef.current);
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    ctxRef.current?.close().catch(() => {});
    streamRef.current = null; ctxRef.current = null;
    setLevel(0);
  }

  async function startRecording() {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      streamRef.current = stream;
      const ctx = new AudioContext();
      ctxRef.current = ctx;
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      ctx.createMediaStreamSource(stream).connect(analyser);
      const data = new Float32Array(analyser.fftSize);
      const tick = () => {
        analyser.getFloatTimeDomainData(data);
        let sum = 0;
        for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
        setLevel(Math.min(1, Math.sqrt(sum / data.length) * 6));
        rafRef.current = requestAnimationFrame(tick);
      };
      tick();

      const chunks: BlobPart[] = [];
      const rec = new MediaRecorder(stream);
      rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
      rec.onstop = async () => {
        stopStream();
        try {
          const wav = await blobToWav(new Blob(chunks, { type: rec.mimeType }));
          setBlob(wav); setFileName("recording.wav");
          setPreviewUrl(URL.createObjectURL(wav));
          if (readScript) setTranscript(script);
        } catch {
          setError("Could not process the recording. Try again or upload a file.");
        }
      };
      recRef.current = rec;
      rec.start(250);
      setRecording(true);
      setSeconds(0);
      timerRef.current = window.setInterval(() => {
        setSeconds((s) => {
          if (s + 1 >= 60) stopRecording();
          return s + 1;
        });
      }, 1000);
    } catch {
      setError("Microphone access was denied or unavailable.");
    }
  }

  function stopRecording() {
    if (recRef.current && recRef.current.state !== "inactive") recRef.current.stop();
    setRecording(false);
  }

  async function onFile(f: File | undefined) {
    if (!f) return;
    setError(null);
    if (f.size > 25 * 1024 * 1024) { setError("File is larger than 25 MB."); return; }
    let out: Blob = f;
    // Formats the backend cannot decode without ffmpeg are converted in-browser.
    if (!/\.(wav|flac|ogg|mp3)$/i.test(f.name)) {
      try { out = await blobToWav(f); } catch { setError("Unsupported audio format."); return; }
    }
    setBlob(out); setFileName(/\.(wav|flac|ogg|mp3)$/i.test(f.name) ? f.name : f.name.replace(/\.[^.]+$/, "") + ".wav");
    setPreviewUrl(URL.createObjectURL(out));
    if (!name) setName(f.name.replace(/\.[^.]+$/, "").slice(0, 40));
  }

  async function submit() {
    if (!blob || !name.trim() || !consent) return;
    setBusy(true); setError(null);
    const fd = new FormData();
    fd.append("file", blob, fileName);
    fd.append("name", name.trim());
    fd.append("consent_given", "true");
    fd.append("reference_language", refLang);
    if (transcript.trim()) fd.append("transcript", transcript.trim());
    try {
      const v = await cloudApi.createVoice(fd);
      onCreated(v);
      reset();
      onClose();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const canSubmit = !!blob && !!name.trim() && consent && !busy && !recording;
  const langName = languages.find((l) => l.code === refLang)?.name ?? "English";

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="fixed inset-0 z-[60] flex items-end justify-center bg-black/70 p-0 backdrop-blur-sm sm:items-center sm:p-6"
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
          onClick={() => !busy && !recording && onClose()}
        >
          <motion.div
            role="dialog" aria-modal="true" aria-labelledby="clone-title"
            className="max-h-[92vh] w-full max-w-xl overflow-y-auto rounded-t-2xl border border-white/10 bg-[#0a0f1e] p-6 shadow-2xl sm:rounded-2xl"
            initial={{ y: 30, opacity: 0 }} animate={{ y: 0, opacity: 1 }} exit={{ y: 30, opacity: 0 }}
            transition={{ type: "spring", damping: 26, stiffness: 300 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-5 flex items-start justify-between gap-4">
              <div>
                <h2 id="clone-title" className="text-xl font-semibold tracking-tight">Clone a voice</h2>
                <p className="mt-1 text-sm text-slate-400">5–30 seconds of clear speech. No training — the voice is ready instantly.</p>
              </div>
              <button onClick={onClose} disabled={busy || recording} className="rounded-full p-2 text-slate-400 hover:bg-white/5 hover:text-white" aria-label="Close">
                <X size={18} />
              </button>
            </div>

            <div className="mb-4 grid grid-cols-2 gap-1 rounded-xl bg-white/5 p-1 text-sm">
              {(["record", "upload"] as Mode[]).map((m) => (
                <button key={m} onClick={() => setMode(m)} disabled={recording}
                  className={`flex items-center justify-center gap-2 rounded-lg py-2 font-medium transition ${mode === m ? "bg-white text-black" : "text-slate-300 hover:text-white"}`}>
                  {m === "record" ? <Mic size={15} /> : <Upload size={15} />}
                  {m === "record" ? "Record" : "Upload file"}
                </button>
              ))}
            </div>

            <label className="mb-4 block text-sm">
              <span className="mb-1.5 block text-slate-300">Language spoken in the recording</span>
              <select value={refLang} onChange={(e) => setRefLang(e.target.value)}
                className="w-full rounded-lg border border-white/10 bg-black/40 px-3 py-2 outline-none focus:border-cyan-300/60">
                {languages.map((l) => <option key={l.code} value={l.code}>{l.name} · {l.native}</option>)}
              </select>
            </label>

            {mode === "record" ? (
              <div className="mb-4 rounded-xl border border-white/10 bg-black/30 p-4">
                <label className="mb-3 flex items-center gap-2 text-xs text-slate-400">
                  <input type="checkbox" checked={readScript} onChange={(e) => setReadScript(e.target.checked)} className="accent-cyan-300" />
                  Read the script below (gives the model an exact transcript → better similarity)
                </label>
                {readScript && <p className="mb-4 text-[15px] leading-relaxed text-slate-100" lang={refLang}>{script}</p>}
                <div className="flex items-center gap-4">
                  <button onClick={recording ? stopRecording : startRecording}
                    className={`grid h-14 w-14 shrink-0 place-items-center rounded-full transition ${recording ? "bg-red-500 text-white" : "bg-white text-black hover:scale-105"}`}
                    aria-label={recording ? "Stop recording" : "Start recording"}>
                    {recording ? <Square size={18} fill="currentColor" /> : <Mic size={20} />}
                  </button>
                  <div className="flex-1">
                    <div className="h-2 overflow-hidden rounded-full bg-white/10">
                      <div className="h-full rounded-full bg-gradient-to-r from-cyan-300 to-violet-400 transition-[width] duration-75" style={{ width: `${level * 100}%` }} />
                    </div>
                    <p className="mt-2 font-mono text-xs text-slate-400">
                      {recording ? `Recording… ${seconds}s` : blob ? "Recorded — preview below" : "Press to start · max 60s"}
                      {recording && seconds < 5 && " · keep going (5s minimum)"}
                    </p>
                  </div>
                </div>
              </div>
            ) : (
              <label className="mb-4 flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-white/15 bg-black/30 px-4 py-8 text-center text-sm text-slate-400 transition hover:border-cyan-300/50 hover:text-slate-200"
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => { e.preventDefault(); onFile(e.dataTransfer.files?.[0]); }}>
                <Upload size={22} />
                <span>Drop an audio file or <span className="text-cyan-300">browse</span></span>
                <span className="text-xs text-slate-500">WAV · MP3 · FLAC · OGG · M4A/WebM (converted in browser) · ≤ 25 MB</span>
                <input type="file" accept="audio/*" className="hidden" onChange={(e) => onFile(e.target.files?.[0])} />
              </label>
            )}

            {previewUrl && (
              <div className="mb-4">
                <p className="mb-1.5 text-xs uppercase tracking-wider text-slate-500">Preview</p>
                <audio src={previewUrl} controls className="w-full" />
              </div>
            )}

            <label className="mb-4 block text-sm">
              <span className="mb-1.5 block text-slate-300">Voice name</span>
              <input value={name} onChange={(e) => setName(e.target.value)} maxLength={100} placeholder="e.g. My narration voice"
                className="w-full rounded-lg border border-white/10 bg-black/40 px-3 py-2 outline-none focus:border-cyan-300/60" />
            </label>

            <label className="mb-4 block text-sm">
              <span className="mb-1.5 block text-slate-300">
                Transcript <span className="text-slate-500">(optional — exact words in the {langName} recording)</span>
              </span>
              <textarea value={transcript} onChange={(e) => setTranscript(e.target.value)} rows={2} maxLength={2000}
                placeholder="Leave empty to auto-transcribe with cloud Whisper"
                className="w-full resize-none rounded-lg border border-white/10 bg-black/40 px-3 py-2 text-sm outline-none focus:border-cyan-300/60" />
            </label>

            <label className="mb-5 flex cursor-pointer items-start gap-3 rounded-xl border border-amber-300/20 bg-amber-300/[0.04] p-3 text-sm">
              <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} className="mt-0.5 h-4 w-4 accent-cyan-300" />
              <span className="text-slate-300">
                I confirm this is <strong>my own voice</strong>, or that I have the speaker's explicit permission to clone it.
                I won't use it to impersonate or deceive anyone.
                <span className="mt-1 block text-xs text-slate-500">
                  Your recording is sent to hosted AI services to generate speech. Without a paid key, these
                  include free Hugging Face Spaces run by third parties.
                </span>
              </span>
            </label>

            {error && (
              <div className="mb-4 flex gap-2 rounded-lg border border-red-400/30 bg-red-500/10 p-3 text-sm text-red-200" role="alert">
                <AlertTriangle size={16} className="mt-0.5 shrink-0" /> {error}
              </div>
            )}

            <button onClick={submit} disabled={!canSubmit}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-white py-3 font-semibold text-black transition hover:bg-cyan-100 disabled:cursor-not-allowed disabled:opacity-30">
              {busy ? <Loader2 size={18} className="animate-spin" /> : <CheckCircle2 size={18} />}
              {busy ? "Validating & preparing voice…" : "Create voice"}
            </button>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
