/**
 * Shared studio UI (frontend/src/components/studio/shared.tsx)
 * Job polling hook, authed audio player, job card, quota notice.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { motion } from "framer-motion";
import { AlertTriangle, Download, Info, Loader2, Square, Trash2 } from "lucide-react";
import { authedAudioUrl } from "../../services/cloudApi";
import { isActive, studioApi } from "../../services/studioApi";
import type { StudioJob } from "../../services/studioApi";
import { WaveformPlayer } from "../cloud/WaveformPlayer";

/** Keeps a list of jobs (history + new), polling the active ones every 2 s. */
export function useStudioJobs(kinds: string[]) {
  const [jobs, setJobs] = useState<StudioJob[]>([]);
  const kindsKey = kinds.join(",");
  const jobsRef = useRef<StudioJob[]>([]);
  jobsRef.current = jobs;

  useEffect(() => {
    studioApi.history(kindsKey.split(","), 30).then(setJobs).catch(() => undefined);
  }, [kindsKey]);

  useEffect(() => {
    const t = setInterval(async () => {
      const active = jobsRef.current.filter(isActive);
      if (!active.length) return;
      const fresh = await Promise.all(active.map((j) => studioApi.job(j.id).catch(() => j)));
      setJobs((prev) => prev.map((j) => fresh.find((f) => f.id === j.id) ?? j));
    }, 2000);
    return () => clearInterval(t);
  }, []);

  const add = useCallback((j: StudioJob) => setJobs((prev) => [j, ...prev.filter((p) => p.id !== j.id)]), []);
  const update = useCallback((j: StudioJob) => setJobs((prev) => prev.map((p) => (p.id === j.id ? j : p))), []);
  const remove = useCallback(async (id: string) => {
    await studioApi.remove(id).catch(() => undefined);
    setJobs((prev) => prev.filter((p) => p.id !== id));
  }, []);
  return { jobs, add, update, remove };
}

export function AuthedPlayer({ path, autoPlay, compact, accent }: { path: string; autoPlay?: boolean; compact?: boolean; accent?: string }) {
  const [url, setUrl] = useState<string | null>(null);
  const [dl, setDl] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    authedAudioUrl(path).then((u) => live && setUrl(u));
    authedAudioUrl(`${path}?download=true`).then((u) => live && setDl(u));
    return () => { live = false; };
  }, [path]);
  if (!url) return <div className="h-12 animate-pulse rounded-lg bg-white/5" />;
  return <WaveformPlayer url={url} downloadUrl={dl} compact={compact} autoPlay={autoPlay} accent={accent} />;
}

export function DownloadLink({ path, label }: { path: string; label: string }) {
  const go = async () => { window.open(await authedAudioUrl(`${path}?download=true`), "_blank"); };
  return (
    <button onClick={go} className="flex items-center gap-1 rounded-lg border border-white/10 px-2 py-1 text-[11px] text-slate-300 hover:bg-white/5">
      <Download size={11} /> {label}
    </button>
  );
}

export function QuotaNotice({ tokenConfigured, children }: { tokenConfigured: boolean; children?: ReactNode }) {
  if (tokenConfigured) return null;
  return (
    <div className="flex gap-2 rounded-xl border border-cyan-300/20 bg-cyan-300/[0.05] p-3 text-xs text-cyan-100/90">
      <Info size={14} className="mt-0.5 shrink-0" />
      <div>
        {children}
        {" "}GPU models run on free Hugging Face ZeroGPU, which only allows a few anonymous runs per day.
        Add a <b>free</b> read token (huggingface.co → Settings → Access Tokens) as <code className="text-cyan-200">HF_TOKEN</code>
        {" "}in <code className="text-cyan-200">backend/.env</code> and restart the backend for a much larger daily quota. No payment needed.
      </div>
    </div>
  );
}

const fmtS = (ms: number | null) => (ms == null ? "–" : ms < 10000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms / 1000)}s`);

export function JobCard({ job, onUpdate, onRemove, primary = "song", extra, accent }: {
  job: StudioJob;
  onUpdate: (j: StudioJob) => void;
  onRemove: (id: string) => void;
  primary?: string;
  extra?: ReactNode;
  accent?: string;
}) {
  const active = isActive(job);
  const stems = Object.keys(job.files).filter((k) => k !== primary && !k.startsWith("chunk_"));
  const chunkReady = job.chunks.filter((c) => c.status === "done" && c.url);
  return (
    <motion.div layout initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}
      className="rounded-2xl border border-white/10 bg-white/[0.03] p-4">
      <div className="mb-2 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="truncate text-sm font-semibold">{job.title}</div>
          <div className="mt-0.5 flex flex-wrap gap-x-3 text-[11px] text-slate-500">
            <span>{new Date(job.created_at * 1000).toLocaleTimeString()}</span>
            {job.meta.engine_label && <span>{job.meta.engine_label}</span>}
            {job.status === "COMPLETED" && <span>total {fmtS(job.elapsed_ms)}</span>}
            {job.ttfa_ms != null && job.kind === "indic_tts" && <span>first audio {fmtS(job.ttfa_ms)}</span>}
          </div>
        </div>
        <div className="flex shrink-0 gap-1">
          {active ? (
            <button onClick={async () => onUpdate(await studioApi.cancel(job.id))} title="Cancel"
              className="rounded-lg p-1.5 text-slate-400 hover:bg-white/5 hover:text-white"><Square size={14} /></button>
          ) : (
            <button onClick={() => onRemove(job.id)} title="Delete"
              className="rounded-lg p-1.5 text-slate-500 hover:bg-white/5 hover:text-red-300"><Trash2 size={14} /></button>
          )}
        </div>
      </div>

      {active && (
        <div className="mb-2">
          <div className="mb-1 flex items-center gap-2 text-xs text-slate-300">
            <Loader2 size={12} className="animate-spin" /> {job.stage} · {fmtS(job.elapsed_ms)}
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
            <motion.div className="h-full rounded-full bg-gradient-to-r from-cyan-300 to-violet-400"
              animate={{ width: `${Math.max(4, job.progress)}%` }} transition={{ duration: 0.6 }} />
          </div>
        </div>
      )}

      {job.status === "FAILED" && (
        <div className="mb-2 flex gap-2 rounded-lg border border-amber-300/25 bg-amber-300/[0.06] p-2.5 text-xs text-amber-100" role="alert">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          <div>
            {job.quota_hit
              ? "The free GPU quota for this model is used up right now. Add a free HF_TOKEN (see the note above) or try again later."
              : "Generation failed."}
            <span className="mt-1 block line-clamp-3 text-amber-200/60">{job.error}</span>
          </div>
        </div>
      )}
      {job.status === "CANCELLED" && <div className="mb-2 text-xs text-slate-500">Cancelled</div>}
      {job.meta.fallback_note && <div className="mb-2 text-[11px] text-amber-200/80">{job.meta.fallback_note}</div>}

      {job.files[primary] ? (
        <AuthedPlayer path={job.files[primary]} accent={accent} />
      ) : active && chunkReady.length > 0 ? (
        <div className="space-y-1.5">
          <div className="text-[11px] text-slate-500">Ready so far (plays while the rest renders):</div>
          {chunkReady.map((c) => <AuthedPlayer key={c.index} path={c.url!} compact accent={accent} />)}
        </div>
      ) : null}

      {stems.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1.5">
          {stems.map((k) => <DownloadLink key={k} path={job.files[k]} label={k.replace(/_/g, " ")} />)}
        </div>
      )}
      {extra}
    </motion.div>
  );
}
