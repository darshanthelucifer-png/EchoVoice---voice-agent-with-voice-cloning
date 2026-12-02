/**
 * VoiceStudioPage — Voice Studio page wrapper (frontend/src/pages/VoiceStudioPage.tsx)
 * --------------------------------------------------------------------------------------
 * Default view: Cloud Studio (hosted voice cloning + multilingual TTS on remote GPUs).
 * The original VoiceStudio (Phases 1-4: Record/Upload → Clean → Profile → Script → Generate,
 * A/B players, similarity scores, Tier picker, RVC training) is preserved under "Classic".
 */

import { useState } from "react";
import { Cloud, Languages, SlidersHorizontal } from "lucide-react";
import { VoiceStudio } from "../components/VoiceStudio";
import { CloudStudio } from "../components/cloud/CloudStudio";
import { IndianVoices } from "../components/studio/IndianVoices";
import type { UserProfile } from "../services/api";

interface VoiceStudioPageProps {
  currentUser: UserProfile | null;
  onOpenAuth: () => void;
}

const STORAGE_KEY = "echovoice_studio_mode";
type Mode = "cloud" | "indian" | "classic";

export function VoiceStudioPage({ currentUser, onOpenAuth }: VoiceStudioPageProps) {
  const [mode, setMode] = useState<Mode>(
    () => (localStorage.getItem(STORAGE_KEY) as Mode) || "cloud",
  );
  const choose = (m: Mode) => { setMode(m); localStorage.setItem(STORAGE_KEY, m); };

  return (
    <div className="min-h-screen pt-16" style={{ background: "linear-gradient(180deg, #000 0%, #050818 100%)" }}>
      <div className="mx-auto flex max-w-7xl justify-end px-4 pt-4 sm:px-6">
        <div className="inline-flex rounded-full border border-white/10 bg-white/[0.03] p-1 text-xs" role="tablist" aria-label="Studio mode">
          {([["cloud", "Cloud Studio", Cloud], ["indian", "Indian Voices", Languages], ["classic", "Classic Studio", SlidersHorizontal]] as const).map(([k, label, Icon]) => (
            <button key={k} role="tab" aria-selected={mode === k} onClick={() => choose(k)}
              className={`flex items-center gap-1.5 rounded-full px-3 py-1.5 font-medium transition ${mode === k ? "bg-white text-black" : "text-slate-400 hover:text-white"}`}>
              <Icon size={13} /> {label}
            </button>
          ))}
        </div>
      </div>
      {mode === "cloud" ? <CloudStudio /> : mode === "indian" ? <IndianVoices /> : <VoiceStudio currentUser={currentUser} onOpenAuth={onOpenAuth} />}
    </div>
  );
}
