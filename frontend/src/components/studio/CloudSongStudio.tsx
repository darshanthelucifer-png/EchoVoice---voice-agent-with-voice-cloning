/**
 * CloudSongStudio (frontend/src/components/studio/CloudSongStudio.tsx)
 * Hosted song creation — no local GPU, no paid API:
 *   Create (lyrics + style), AI Songwriter (idea -> lyrics + song), Sing in my voice (any language),
 *   Cover / voice swap (re-sing a song in your cloned voice), Sanskrit chant, and a quick remixer.
 */

import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Disc3, Feather, Flower2, Loader2, Mic, Music2, Repeat, SlidersHorizontal, Sparkles, Upload, Wand2,
} from "lucide-react";
import { cloudApi } from "../../services/cloudApi";
import type { CloudVoice } from "../../services/cloudApi";
import { studioApi } from "../../services/studioApi";
import type { SongCatalog, StudioJob } from "../../services/studioApi";
import { JobCard, QuotaNotice, useStudioJobs } from "./shared";
import { Slider } from "./IndianVoices";

type Mode = "create" | "write" | "sing" | "cover" | "chant";

const MODES: { key: Mode; label: string; hint: string; icon: typeof Music2 }[] = [
  { key: "create", label: "Create song", hint: "Your lyrics + a style → full song with vocals", icon: Music2 },
  { key: "write", label: "AI songwriter", hint: "Describe it in one line; AI writes the lyrics and the song", icon: Feather },
  { key: "sing", label: "Sing in my voice", hint: "Your cloned voice sings your lyrics, any language", icon: Mic },
  { key: "cover", label: "Voice swap / cover", hint: "Re-sing a song in your cloned voice", icon: Repeat },
  { key: "chant", label: "Sanskrit chant", hint: "Meter-aware śloka chanting", icon: Flower2 },
];

const SAMPLE_LYRICS: Record<string, string> = {
  hi: "[verse]\nतुम हो तो सब कुछ है, तुम बिन कुछ भी नहीं\nदिल की हर धड़कन में बस तुम ही हो कहीं\n\n[chorus]\nचलो साथ चलें हम, इन राहों पे\nसपनों के उस पार, तारों की छाँव पे",
  kn: "[verse]\nಚಂದ್ರ ಬಂದ ಬಾನಿನಲ್ಲಿ, ತಂಪು ತಂದ ಗಾಳಿಯಲ್ಲಿ\nನಿನ್ನ ನೆನಪು ಬಂತು ನನಗೆ, ಹಾಡು ಹಾಡು ಮನವೆ\n\n[chorus]\nಬಾ ಬಾ ನನ್ನ ಜೊತೆಗೆ, ಹೊಸ ಕನಸಿನ ಕಡೆಗೆ",
  ta: "[verse]\nநிலவே நிலவே நீ எங்கே போனாய்\nஎன் மனதில் ஒரு பாடல் தந்தாய்\n\n[chorus]\nவா வா என்னுடன், புதிய கனவுகளுடன்",
  te: "[verse]\nచందమామ రావే, జాబిల్లి రావే\nనా మనసులో పాటై రావే\n\n[chorus]\nరా రా నాతో, కొత్త కలలతో",
  sa: "[verse]\nॐ सह नाववतु सह नौ भुनक्तु\nसह वीर्यं करवावहै\n\n[chorus]\nतेजस्वि नावधीतमस्तु मा विद्विषावहै",
  en: "[verse]\nCity lights are fading slow, I can feel the night\nEvery word you never said is shining in your eyes\n\n[chorus]\nHold on, we are the stars tonight",
};

const CHANT_SAMPLE = "वसुदेवसुतं देवं कंसचाणूरमर्दनम् ।\nदेवकीपरमानन्दं कृष्णं वन्दे जगद्गुरुम् ॥";

const card = "rounded-2xl border border-white/10 bg-white/[0.03] p-5";
const input = "w-full rounded-xl border border-white/10 bg-black/40 px-3 py-2.5 text-sm outline-none focus:border-violet-300/60";
const lbl = "mb-1.5 block text-xs font-medium uppercase tracking-wider text-slate-500";

export function CloudSongStudio() {
  const [cat, setCat] = useState<SongCatalog | null>(null);
  const [voices, setVoices] = useState<CloudVoice[]>([]);
  const [mode, setMode] = useState<Mode>("create");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const { jobs, add, update, remove } = useStudioJobs(["song", "compose", "sing", "cover", "chant", "remix"]);

  // form state
  const [language, setLanguage] = useState("hi");
  const [style, setStyle] = useState("bollywood_romantic");
  const [customTags, setCustomTags] = useState("");
  const [lyrics, setLyrics] = useState(SAMPLE_LYRICS.hi);
  const [duration, setDuration] = useState(60);
  const [instrumental, setInstrumental] = useState(false);
  const [allowCpu, setAllowCpu] = useState(false);
  const [idea, setIdea] = useState("A soulful Hindi monsoon love song with flute, tabla and soft female vocals");
  const [voiceId, setVoiceId] = useState("");
  const [instruct, setInstruct] = useState("");
  const [singSpeed, setSingSpeed] = useState(1.0);
  const [backing, setBacking] = useState<string>("bollywood_romantic");
  const [songFile, setSongFile] = useState<File | null>(null);
  const [rights, setRights] = useState(false);
  const [semitones, setSemitones] = useState(0);
  const [chantText, setChantText] = useState(CHANT_SAMPLE);
  const [meter, setMeter] = useState("__auto__");

  useEffect(() => {
    studioApi.songCatalog().then(setCat).catch((e) => setErr((e as Error).message));
    cloudApi.voices().then((v) => { setVoices(v); if (v[0]) setVoiceId(v[0].id); }).catch(() => undefined);
  }, []);

  const pickLanguage = (code: string) => {
    setLanguage(code);
    if (Object.values(SAMPLE_LYRICS).includes(lyrics) || !lyrics.trim()) setLyrics(SAMPLE_LYRICS[code] ?? SAMPLE_LYRICS.en);
  };

  async function submit() {
    setBusy(true); setErr(null);
    try {
      let job: StudioJob;
      if (mode === "create") {
        job = await studioApi.createSong({ style, custom_tags: customTags, lyrics, language, duration,
          seed: 0, instrumental, allow_cpu: allowCpu });
      } else if (mode === "write") {
        job = await studioApi.compose({ description: idea, duration, seed: 0 });
      } else if (mode === "sing") {
        job = await studioApi.sing({ voice_id: voiceId, lyrics: lyrics.replace(/\[[^\]]*\]\n?/g, "").trim(), language,
          instruct, speed: singSpeed, backing_style: backing || null, duration, vocal_db: 0, backing_db: -4 });
      } else if (mode === "cover") {
        const fd = new FormData();
        fd.append("voice_id", voiceId);
        fd.append("rights_confirmed", String(rights));
        fd.append("semitones", String(semitones));
        if (songFile) fd.append("file", songFile);
        job = await studioApi.cover(fd);
      } else {
        job = await studioApi.chant({ text: chantText, meter, seed: 60 });
      }
      add(job);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function singInMyVoice(src: StudioJob) {
    if (!voiceId) { setErr("Clone a voice first in Voice Studio → Cloud Studio."); return; }
    setErr(null);
    const fd = new FormData();
    fd.append("voice_id", voiceId);
    fd.append("source_job_id", src.id);
    fd.append("semitones", "0");
    try { add(await studioApi.cover(fd)); } catch (e) { setErr((e as Error).message); }
  }

  const needsVoice = mode === "sing" || mode === "cover";
  const disabled = busy || (needsVoice && !voiceId) || (mode === "cover" && (!songFile || !rights))
    || (mode === "create" && !instrumental && !lyrics.trim()) || (mode === "sing" && !lyrics.trim());

  return (
    <div className="mx-auto grid max-w-7xl gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[1.2fr_1fr]">
      <section className="space-y-5">
        <header>
          <h1 className="flex items-center gap-2 text-2xl font-semibold tracking-tight">
            <Disc3 className="text-violet-300" size={24} /> Song Studio
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Make full songs, sing in your own voice in any language, swap voices on a track, or chant Sanskrit ślokas.
            Everything runs on hosted models: no GPU, no paid API, nothing downloaded to your PC.
          </p>
        </header>

        {cat && <QuotaNotice tokenConfigured={cat.hf_token_configured}>Song models need a GPU.</QuotaNotice>}

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-5" role="tablist">
          {MODES.map(({ key, label, icon: Icon }) => (
            <button key={key} role="tab" aria-selected={mode === key} onClick={() => setMode(key)}
              className={`flex flex-col items-center gap-1.5 rounded-xl border px-2 py-3 text-xs transition ${mode === key
                ? "border-violet-300/60 bg-violet-300/10 text-white" : "border-white/10 text-slate-400 hover:border-white/25 hover:text-white"}`}>
              <Icon size={18} /> {label}
            </button>
          ))}
        </div>
        <p className="-mt-2 text-xs text-slate-500">{MODES.find((m) => m.key === mode)?.hint}</p>

        <AnimatePresence mode="wait">
          <motion.div key={mode} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
            className={`${card} space-y-4`}>
            {needsVoice && (
              <div>
                <label className={lbl} htmlFor="song-voice">Your cloned voice</label>
                {voices.length ? (
                  <select id="song-voice" value={voiceId} onChange={(e) => setVoiceId(e.target.value)} className={input}>
                    {voices.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
                  </select>
                ) : (
                  <p className="text-sm text-amber-200/80">No cloned voice yet. Create one in Voice Studio → Cloud Studio → Clone (needs your consent).</p>
                )}
              </div>
            )}

            {(mode === "create" || mode === "sing") && cat && (
              <div>
                <label className={lbl} htmlFor="song-lang">Language</label>
                <select id="song-lang" value={language} onChange={(e) => pickLanguage(e.target.value)} className={input}>
                  {cat.languages.map((l) => <option key={l.code} value={l.code}>{l.name}</option>)}
                </select>
              </div>
            )}

            {mode === "create" && cat && (
              <>
                <div>
                  <span className={lbl}>Style</span>
                  <div className="flex flex-wrap gap-1.5">
                    {cat.styles.map((s) => (
                      <button key={s.key} onClick={() => setStyle(s.key)} title={s.tags}
                        className={`rounded-full border px-3 py-1 text-xs ${style === s.key
                          ? "border-violet-300/60 bg-violet-300/10 text-white" : "border-white/10 text-slate-400 hover:text-white"}`}>
                        {s.label}
                      </button>
                    ))}
                  </div>
                </div>
                <input value={customTags} onChange={(e) => setCustomTags(e.target.value)} className={input}
                  placeholder="Extra sound tags (optional): e.g. male vocals, 90 bpm, sitar solo" />
              </>
            )}

            {(mode === "create" || mode === "sing") && (
              <div>
                <label className={lbl} htmlFor="song-lyrics">Lyrics</label>
                <textarea id="song-lyrics" value={lyrics} onChange={(e) => setLyrics(e.target.value)} rows={8}
                  disabled={mode === "create" && instrumental}
                  className={`${input} resize-y font-[450] leading-relaxed disabled:opacity-40`} />
                <p className="mt-1 text-[11px] text-slate-500">
                  {mode === "create" ? "Use [verse], [chorus], [bridge] tags to shape the song. Any script works."
                    : "Section tags are removed; keep it to a few lines per take for best results."}
                </p>
              </div>
            )}

            {mode === "write" && (
              <div>
                <label className={lbl} htmlFor="song-idea">Describe your song</label>
                <textarea id="song-idea" value={idea} onChange={(e) => setIdea(e.target.value)} rows={3} className={`${input} resize-y`} />
              </div>
            )}

            {mode === "sing" && cat && (
              <>
                <input value={instruct} onChange={(e) => setInstruct(e.target.value)} className={input}
                  placeholder="Singing direction (optional): e.g. soft and emotional, slow ballad" />
                <div className="grid gap-4 sm:grid-cols-2">
                  <div>
                    <label className={lbl} htmlFor="sing-backing">Backing music</label>
                    <select id="sing-backing" value={backing} onChange={(e) => setBacking(e.target.value)} className={input}>
                      <option value="">None (a cappella)</option>
                      {cat.styles.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}
                    </select>
                  </div>
                  <Slider label="Singing pace" value={singSpeed} min={0.7} max={1.3} step={0.05}
                    fmt={(v) => `${v.toFixed(2)}×`} onChange={setSingSpeed} />
                </div>
              </>
            )}

            {mode === "cover" && (
              <>
                <label className="flex cursor-pointer flex-col items-center gap-2 rounded-xl border border-dashed border-white/15 p-6 text-center text-sm text-slate-400 hover:border-violet-300/50">
                  <Upload size={20} />
                  {songFile ? <span className="text-white">{songFile.name}</span> : "Choose a song (MP3, WAV, FLAC, OGG, M4A · max 40 MB)"}
                  <input type="file" accept=".mp3,.wav,.flac,.ogg,.m4a,audio/*" className="hidden"
                    onChange={(e) => setSongFile(e.target.files?.[0] ?? null)} />
                </label>
                <div className="grid gap-4 sm:grid-cols-2">
                  <Slider label="Key shift" value={semitones} min={-12} max={12} step={1}
                    fmt={(v) => (v > 0 ? `+${v} st` : `${v} st`)} onChange={setSemitones} />
                  <p className="text-xs text-slate-400">
                    Vocals are separated with HT-Demucs on a free shared CPU: no key needed, but it often takes 5–20 minutes.
                  </p>
                </div>
                <label className="flex items-start gap-2 text-xs text-slate-300">
                  <input type="checkbox" checked={rights} onChange={(e) => setRights(e.target.checked)} className="mt-0.5 accent-violet-300" />
                  I own this song or have permission to make a cover of it, and the selected voice is mine or I have permission to use it.
                </label>
                <p className="text-[11px] text-slate-500">Tip: songs made in this studio have a "Sing it in my voice" button, no upload needed.</p>
              </>
            )}

            {mode === "chant" && cat && (
              <>
                <div>
                  <label className={lbl} htmlFor="chant-text">Śloka (Devanagari or any Indic script)</label>
                  <textarea id="chant-text" value={chantText} onChange={(e) => setChantText(e.target.value)} rows={4}
                    className={`${input} resize-y text-base leading-relaxed`} />
                </div>
                <div>
                  <label className={lbl} htmlFor="chant-meter">Meter (chandas)</label>
                  <select id="chant-meter" value={meter} onChange={(e) => setMeter(e.target.value)} className={input}>
                    {cat.chant_meters.map((m) => <option key={m} value={m}>{m === "__auto__" ? "Detect automatically" : m}</option>)}
                  </select>
                </div>
              </>
            )}

            {(mode === "create" || mode === "write" || (mode === "sing" && backing)) && (
              <Slider label="Length" value={duration} min={15} max={180} step={5} fmt={(v) => `${v}s`} onChange={setDuration} />
            )}
            {mode === "create" && (
              <div className="flex flex-wrap gap-x-5 gap-y-2 text-sm text-slate-300">
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={instrumental} onChange={(e) => setInstrumental(e.target.checked)} className="accent-violet-300" />
                  Instrumental only
                </label>
                <label className="flex items-center gap-2" title="Uses a free CPU Space when GPU quota is used up. Can take 30+ minutes.">
                  <input type="checkbox" checked={allowCpu} onChange={(e) => setAllowCpu(e.target.checked)} className="accent-violet-300" />
                  Allow slow free-CPU fallback
                </label>
              </div>
            )}

            {err && <div className="rounded-lg border border-red-400/30 bg-red-500/10 p-3 text-sm text-red-200" role="alert">{err}</div>}

            <button onClick={submit} disabled={disabled}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-violet-300 to-cyan-300 py-3 text-sm font-semibold text-black transition hover:brightness-105 disabled:opacity-40">
              {busy ? <Loader2 size={16} className="animate-spin" /> : mode === "write" ? <Sparkles size={16} /> : <Wand2 size={16} />}
              {{ create: "Create song", write: "Write & produce", sing: "Sing it", cover: "Make cover", chant: "Chant" }[mode]}
            </button>
          </motion.div>
        </AnimatePresence>
      </section>

      <section className="space-y-3">
        <div className="text-xs font-medium uppercase tracking-wider text-slate-500">Your songs</div>
        {jobs.length === 0 && (
          <div className="rounded-2xl border border-dashed border-white/10 p-8 text-center text-sm text-slate-500">
            Songs you make appear here, with stems to download and a quick remixer.
          </div>
        )}
        {jobs.map((j) => (
          <JobCard key={j.id} job={j} onUpdate={update} onRemove={remove} accent="#c4b5fd"
            extra={<JobExtras job={j} onRemix={add} onSing={() => singInMyVoice(j)} canSing={voices.length > 0} />} />
        ))}
      </section>
    </div>
  );
}

function JobExtras({ job, onRemix, onSing, canSing }: {
  job: StudioJob; onRemix: (j: StudioJob) => void; onSing: () => void; canSing: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [vocal, setVocal] = useState(0);
  const [music, setMusic] = useState(-3);
  const [key, setKey] = useState(0);
  const [busy, setBusy] = useState(false);
  const done = job.status === "COMPLETED";
  const remixable = done && job.files.vocals && job.files.instrumental;
  const lyrics = job.meta.lyrics || (job.kind === "song" ? String(job.params.lyrics || "") : "");

  return (
    <div className="mt-2 space-y-2">
      {lyrics && done && (
        <details className="text-xs text-slate-400">
          <summary className="cursor-pointer text-slate-500 hover:text-slate-300">Lyrics{job.meta.tags ? " & tags" : ""}</summary>
          {job.meta.tags && <p className="mt-1 text-[11px] text-violet-200/70">{job.meta.tags}</p>}
          <pre className="mt-1 whitespace-pre-wrap font-sans leading-relaxed">{lyrics}</pre>
        </details>
      )}
      {job.kind === "chant" && done && typeof job.meta.analysis === "string" && job.meta.analysis && (
        <details className="text-xs text-slate-400">
          <summary className="cursor-pointer text-slate-500 hover:text-slate-300">Meter analysis</summary>
          <pre className="mt-1 whitespace-pre-wrap font-sans">{job.meta.analysis}</pre>
        </details>
      )}
      <div className="flex flex-wrap gap-2">
        {done && (job.kind === "song" || job.kind === "compose") && canSing && (
          <button onClick={onSing} className="flex items-center gap-1.5 rounded-lg border border-violet-300/30 px-2.5 py-1.5 text-xs text-violet-100 hover:bg-violet-300/10">
            <Mic size={12} /> Sing it in my voice
          </button>
        )}
        {remixable && (
          <button onClick={() => setOpen((o) => !o)} className="flex items-center gap-1.5 rounded-lg border border-white/10 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-white/5">
            <SlidersHorizontal size={12} /> Remix
          </button>
        )}
      </div>
      {open && remixable && (
        <div className="space-y-3 rounded-xl border border-white/10 bg-black/30 p-3">
          <Slider label="Vocals" value={vocal} min={-12} max={9} step={1} fmt={(v) => `${v > 0 ? "+" : ""}${v} dB`} onChange={setVocal} />
          <Slider label="Music" value={music} min={-18} max={6} step={1} fmt={(v) => `${v > 0 ? "+" : ""}${v} dB`} onChange={setMusic} />
          <Slider label="Key" value={key} min={-6} max={6} step={1} fmt={(v) => `${v > 0 ? "+" : ""}${v} st`} onChange={setKey} />
          <button disabled={busy} onClick={async () => {
            setBusy(true);
            try { onRemix(await studioApi.remix({ job_id: job.id, vocal_db: vocal, backing_db: music, semitones: key })); setOpen(false); }
            finally { setBusy(false); }
          }} className="w-full rounded-lg bg-white py-2 text-xs font-semibold text-black disabled:opacity-40">
            {busy ? "Starting…" : "Render remix"}
          </button>
        </div>
      )}
    </div>
  );
}
