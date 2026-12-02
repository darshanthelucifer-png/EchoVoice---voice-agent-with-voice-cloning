/**
 * IndianVoices (frontend/src/components/studio/IndianVoices.tsx)
 * Ready-made voices for 20 Indian languages incl. Sanskrit — no cloning, no key needed for
 * Sanskrit (free CPU engine); other languages use free ZeroGPU Spaces.
 */

import { useEffect, useMemo, useState } from "react";
import { Gauge, Languages, Loader2, Mic2, Sparkles, Wand2 } from "lucide-react";
import { studioApi } from "../../services/studioApi";
import type { IndicCatalog, PresetVoice } from "../../services/studioApi";
import { JobCard, QuotaNotice, useStudioJobs } from "./shared";

const ENGINE_BADGE: Record<string, string> = {
  parler: "Indic Parler",
  mithi: "Mithi",
  alpa: "Free CPU · no key",
};

export function IndianVoices() {
  const [cat, setCat] = useState<IndicCatalog | null>(null);
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [lang, setLang] = useState("hi");
  const [voiceId, setVoiceId] = useState<string>("");
  const [text, setText] = useState("");
  const [speed, setSpeed] = useState(1.0);
  const [pitch, setPitch] = useState(0);
  const [expressive, setExpressive] = useState(0.5);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const { jobs, add, update, remove } = useStudioJobs(["indic_tts"]);

  useEffect(() => {
    studioApi.indicCatalog().then(setCat).catch((e) => setLoadErr((e as Error).message));
  }, []);

  const language = useMemo(() => cat?.languages.find((l) => l.code === lang), [cat, lang]);
  useEffect(() => {
    if (!language) return;
    setVoiceId(language.voices[0]?.id ?? "");
    setText(language.sample);
  }, [language]);
  const voice: PresetVoice | undefined = language?.voices.find((v) => v.id === voiceId);

  async function generate() {
    if (!voice || !text.trim()) return;
    setBusy(true); setErr(null);
    try {
      add(await studioApi.indicGenerate({ voice_id: voice.id, text, speed, pitch, expressive }));
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (loadErr) return <div className="p-8 text-sm text-red-300">{loadErr}</div>;
  if (!cat) return <div className="flex items-center gap-2 p-8 text-sm text-slate-400"><Loader2 size={14} className="animate-spin" /> Loading voices…</div>;

  return (
    <div className="mx-auto grid max-w-7xl gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[1.15fr_1fr]">
      <section className="space-y-5">
        <header>
          <h1 className="flex items-center gap-2 text-2xl font-semibold tracking-tight">
            <Languages className="text-cyan-300" size={24} /> Indian Voices
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Ready-made natural voices for {cat.languages.length} Indian languages including Sanskrit. No recording, no cloning.
            Everything runs on hosted models; nothing is downloaded to your PC.
          </p>
        </header>

        <QuotaNotice tokenConfigured={cat.hf_token_configured}>
          Sanskrit (Alpa) voices are free with no limits.
        </QuotaNotice>

        <div>
          <div className="mb-2 text-xs font-medium uppercase tracking-wider text-slate-500">Language</div>
          <div className="flex flex-wrap gap-1.5">
            {cat.languages.map((l) => (
              <button key={l.code} onClick={() => setLang(l.code)}
                className={`rounded-full border px-3 py-1.5 text-xs transition ${lang === l.code
                  ? "border-cyan-300/60 bg-cyan-300/10 text-white" : "border-white/10 text-slate-400 hover:border-white/25 hover:text-white"}`}>
                <span className="font-medium">{l.native}</span>
                {l.native !== l.name && <span className="ml-1 text-slate-500">{l.name}</span>}
              </button>
            ))}
          </div>
        </div>

        <div>
          <div className="mb-2 text-xs font-medium uppercase tracking-wider text-slate-500">Voice</div>
          <div className="grid gap-2 sm:grid-cols-2">
            {language?.voices.map((v) => (
              <button key={v.id} onClick={() => setVoiceId(v.id)}
                className={`flex items-center gap-3 rounded-xl border p-3 text-left transition ${voiceId === v.id
                  ? "border-cyan-300/60 bg-cyan-300/[0.07]" : "border-white/10 bg-white/[0.02] hover:border-white/25"}`}>
                <span className={`grid h-9 w-9 shrink-0 place-items-center rounded-full text-sm font-semibold text-black ${v.gender === "female"
                  ? "bg-gradient-to-br from-pink-300 to-violet-400" : "bg-gradient-to-br from-cyan-300 to-blue-400"}`}>
                  {v.name[0]}
                </span>
                <span className="min-w-0">
                  <span className="block truncate text-sm font-medium">{v.name}</span>
                  <span className="block truncate text-[11px] text-slate-500">{v.gender} · {v.style}</span>
                </span>
                <span className={`ml-auto shrink-0 rounded-full px-2 py-0.5 text-[10px] ${v.keyless ? "bg-emerald-400/15 text-emerald-200" : "bg-white/5 text-slate-400"}`}>
                  {ENGINE_BADGE[v.engine]}
                </span>
              </button>
            ))}
          </div>
        </div>

        <div>
          <label htmlFor="indic-text" className="mb-2 block text-xs font-medium uppercase tracking-wider text-slate-500">Text</label>
          <textarea id="indic-text" value={text} onChange={(e) => setText(e.target.value)} rows={6} maxLength={5000}
            dir={lang === "ur" ? "rtl" : "ltr"}
            className="w-full resize-y rounded-xl border border-white/10 bg-black/40 px-4 py-3 text-[15px] leading-relaxed outline-none focus:border-cyan-300/60" />
          <div className="mt-1 text-right text-[11px] text-slate-500">{text.length} / 5000</div>
        </div>

        <div className="grid gap-4 sm:grid-cols-3">
          <Slider icon={<Gauge size={13} />} label="Speed" value={speed} min={0.6} max={1.6} step={0.05}
            fmt={(v) => `${v.toFixed(2)}×`} onChange={setSpeed} />
          <Slider icon={<Mic2 size={13} />} label="Pitch" value={pitch} min={-4} max={4} step={0.5}
            fmt={(v) => (v > 0 ? `+${v}` : `${v}`)} onChange={setPitch} />
          <Slider icon={<Sparkles size={13} />} label="Expression" value={expressive} min={0} max={1} step={0.05}
            fmt={(v) => (v < 0.33 ? "Calm" : v < 0.66 ? "Natural" : "Lively")} onChange={setExpressive} />
        </div>
        {voice?.engine === "mithi" && (
          <p className="text-[11px] text-slate-500">Mithi has no native speed/pitch control; those are applied as audio processing.</p>
        )}

        {err && <div className="rounded-lg border border-red-400/30 bg-red-500/10 p-3 text-sm text-red-200" role="alert">{err}</div>}

        <button onClick={generate} disabled={busy || !voice || !text.trim()}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-white py-3 text-sm font-semibold text-black transition hover:brightness-95 disabled:opacity-40">
          {busy ? <Loader2 size={16} className="animate-spin" /> : <Wand2 size={16} />} Speak with {voice?.name ?? "voice"}
        </button>
      </section>

      <section className="space-y-3">
        <div className="text-xs font-medium uppercase tracking-wider text-slate-500">Generations</div>
        {jobs.length === 0 && (
          <div className="rounded-2xl border border-dashed border-white/10 p-8 text-center text-sm text-slate-500">
            Your speech will appear here. Long text plays part by part while the rest renders.
          </div>
        )}
        {jobs.map((j) => (
          <JobCard key={j.id} job={j} onUpdate={update} onRemove={remove} primary="audio"
            extra={<p className="mt-2 line-clamp-2 text-xs text-slate-500">{String(j.params.text ?? "")}</p>} />
        ))}
      </section>
    </div>
  );
}

export function Slider({ icon, label, value, min, max, step, fmt, onChange }: {
  icon?: React.ReactNode; label: string; value: number; min: number; max: number; step: number;
  fmt: (v: number) => string; onChange: (v: number) => void;
}) {
  return (
    <label className="block">
      <span className="mb-1 flex items-center justify-between text-xs text-slate-400">
        <span className="flex items-center gap-1.5">{icon}{label}</span>
        <span className="tabular-nums text-slate-200">{fmt(value)}</span>
      </span>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))} className="w-full accent-cyan-300" />
    </label>
  );
}
