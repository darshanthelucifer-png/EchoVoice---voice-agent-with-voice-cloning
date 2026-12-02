/**
 * WaveformPlayer (frontend/src/components/cloud/WaveformPlayer.tsx)
 * Interactive waveform audio player built on wavesurfer.js (click/drag to seek, space to toggle).
 */

import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import { Download, Pause, Play } from "lucide-react";

interface Props {
  url: string | null;
  downloadUrl?: string | null;
  height?: number;
  compact?: boolean;
  autoPlay?: boolean;
  accent?: string;
}

function fmt(t: number): string {
  if (!isFinite(t)) return "0:00";
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function WaveformPlayer({ url, downloadUrl, height = 72, compact = false, autoPlay = false, accent = "#64CEFB" }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const [ready, setReady] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!containerRef.current || !url) return;
    setReady(false); setPlaying(false); setTime(0); setError(null);
    const ws = WaveSurfer.create({
      container: containerRef.current,
      height,
      waveColor: "rgba(255,255,255,0.18)",
      progressColor: accent,
      cursorColor: "rgba(255,255,255,0.7)",
      cursorWidth: 1,
      barWidth: 2,
      barGap: 2,
      barRadius: 2,
      normalize: true,
      url,
    });
    wsRef.current = ws;
    ws.on("ready", (d: number) => { setReady(true); setDuration(d); if (autoPlay) ws.play().catch(() => {}); });
    ws.on("timeupdate", (t: number) => setTime(t));
    ws.on("play", () => setPlaying(true));
    ws.on("pause", () => setPlaying(false));
    ws.on("finish", () => setPlaying(false));
    ws.on("error", (e: unknown) => setError(String((e as Error)?.message || e)));
    return () => { ws.destroy(); wsRef.current = null; };
  }, [url, height, accent, autoPlay]);

  if (!url) return null;

  return (
    <div
      className="flex items-center gap-3 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2"
      onKeyDown={(e) => { if (e.code === "Space") { e.preventDefault(); wsRef.current?.playPause(); } }}
      tabIndex={0}
      aria-label="Audio player"
    >
      <button
        type="button"
        onClick={() => wsRef.current?.playPause()}
        disabled={!ready}
        aria-label={playing ? "Pause" : "Play"}
        className="grid shrink-0 place-items-center rounded-full text-black transition hover:scale-105 disabled:opacity-40"
        style={{ width: compact ? 32 : 44, height: compact ? 32 : 44, background: accent }}
      >
        {playing ? <Pause size={compact ? 14 : 18} fill="currentColor" /> : <Play size={compact ? 14 : 18} fill="currentColor" className="ml-0.5" />}
      </button>
      <div className="min-w-0 flex-1">
        <div ref={containerRef} className={ready ? "" : "animate-pulse"} />
        {error && <p className="mt-1 text-xs text-red-300">Could not load audio: {error}</p>}
      </div>
      <span className="w-20 shrink-0 text-right font-mono text-xs tabular-nums text-slate-400">
        {fmt(time)} / {fmt(duration)}
      </span>
      {downloadUrl && (
        <a
          href={downloadUrl}
          download
          className="grid h-9 w-9 shrink-0 place-items-center rounded-full border border-white/10 text-slate-300 transition hover:border-white/30 hover:text-white"
          aria-label="Download audio"
          title="Download WAV"
        >
          <Download size={16} />
        </a>
      )}
    </div>
  );
}
