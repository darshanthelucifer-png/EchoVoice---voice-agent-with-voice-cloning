"""
Cloud TTS benchmark (backend/scripts/benchmark_cloud_tts.py)
-----------------------------------------------------------
Runs REAL hosted generations through the running EchoVoice API and reports measured
time-to-first-audio (TTFA), total time, real-time factor, model/provider used and cost.

Usage (API running on :8000, a cloned voice owned by the login user):
    python scripts/benchmark_cloud_tts.py --voice "My voice" --langs en,hi,kn,ta,te,es,fr,de,ja,ar
    python scripts/benchmark_cloud_tts.py --voice "My voice" --langs en --emotions neutral,happy,excited

Audio files are saved to data/cloud/benchmarks/ so pronunciation and voice consistency
can be checked by listening. Requires only `httpx`.
"""

import argparse
import json
import time
from pathlib import Path

import httpx

TEXTS = {
    "en": "Good morning! Today we are testing how natural my cloned voice sounds across languages.",
    "hi": "सुप्रभात! आज हम परख रहे हैं कि मेरी क्लोन की गई आवाज़ अलग-अलग भाषाओं में कितनी स्वाभाविक लगती है।",
    "kn": "ಶುಭೋದಯ! ಇಂದು ನನ್ನ ಕ್ಲೋನ್ ಮಾಡಿದ ಧ್ವನಿ ಬೇರೆ ಬೇರೆ ಭಾಷೆಗಳಲ್ಲಿ ಎಷ್ಟು ಸಹಜವಾಗಿದೆ ಎಂದು ಪರೀಕ್ಷಿಸುತ್ತಿದ್ದೇವೆ.",
    "ta": "காலை வணக்கம்! இன்று என் குளோன் செய்யப்பட்ட குரல் பல மொழிகளில் எவ்வளவு இயல்பாக ஒலிக்கிறது என்று சோதிக்கிறோம்.",
    "te": "శుభోదయం! ఈ రోజు నా క్లోన్ చేసిన గొంతు వేర్వేరు భాషల్లో ఎంత సహజంగా ఉందో పరీక్షిస్తున్నాం.",
    "ml": "സുപ്രഭാതം! ഇന്ന് എന്റെ ക്ലോൺ ചെയ്ത ശബ്ദം വിവിധ ഭാഷകളിൽ എത്ര സ്വാഭാവികമാണെന്ന് പരിശോധിക്കുന്നു.",
    "mr": "सुप्रभात! आज आम्ही तपासत आहोत की माझा क्लोन केलेला आवाज वेगवेगळ्या भाषांमध्ये किती नैसर्गिक वाटतो.",
    "bn": "সুপ্রভাত! আজ আমরা পরীক্ষা করছি আমার ক্লোন করা কণ্ঠ বিভিন্ন ভাষায় কতটা স্বাভাবিক শোনায়।",
    "gu": "સુપ્રભાત! આજે અમે ચકાસી રહ્યા છીએ કે મારો ક્લોન કરેલો અવાજ જુદી જુદી ભાષાઓમાં કેટલો કુદરતી લાગે છે.",
    "es": "¡Buenos días! Hoy probamos lo natural que suena mi voz clonada en distintos idiomas.",
    "fr": "Bonjour ! Aujourd'hui, nous testons à quel point ma voix clonée sonne naturelle dans plusieurs langues.",
    "de": "Guten Morgen! Heute testen wir, wie natürlich meine geklonte Stimme in verschiedenen Sprachen klingt.",
    "ja": "おはようございます！今日は、複製した私の声がいろいろな言語でどれだけ自然に聞こえるかを試します。",
    "ar": "صباح الخير! اليوم نختبر مدى طبيعية صوتي المستنسخ في لغات مختلفة.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000/api/v1")
    ap.add_argument("--email", default="demo@echovoice.ai")
    ap.add_argument("--password", default="DemoPassword123!")
    ap.add_argument("--voice", required=True, help="voice name or id")
    ap.add_argument("--langs", default="en,hi,kn")
    ap.add_argument("--emotions", default="neutral")
    ap.add_argument("--out", default="data/cloud/benchmarks")
    a = ap.parse_args()

    tok = httpx.post(f"{a.api}/auth/login", json={"email": a.email, "password": a.password}).json()["data"]["access_token"]
    H = {"Authorization": f"Bearer {tok}"}
    voices = httpx.get(f"{a.api}/cloud/voices", headers=H).json()["data"]
    voice = next((v for v in voices if a.voice in (v["id"], v["name"])), None)
    if not voice:
        raise SystemExit(f"Voice '{a.voice}' not found. Available: {[v['name'] for v in voices]}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    origin = a.api.rsplit("/api/", 1)[0]

    rows = []
    for lang in a.langs.split(","):
        for emo in a.emotions.split(","):
            text = TEXTS.get(lang, TEXTS["en"])
            t0 = time.time()
            r = httpx.post(f"{a.api}/cloud/generate", headers=H, timeout=30, json={
                "voice_id": voice["id"], "text": text, "language": lang,
                "emotion": None if emo == "neutral" else emo})
            if r.status_code != 202:
                rows.append({"lang": lang, "emotion": emo, "status": f"HTTP {r.status_code}", "error": r.text[:200]})
                continue
            jid = r.json()["data"]["id"]
            while True:
                j = httpx.get(f"{a.api}/cloud/jobs/{jid}", headers=H).json()["data"]
                if j["status"] not in ("QUEUED", "RUNNING"):
                    break
                time.sleep(0.3)
            row = {"lang": lang, "emotion": emo, "status": j["status"], "ttfa_ms": j.get("ttfa_ms"),
                   "total_ms": j.get("elapsed_ms"), "models": j.get("models_used"),
                   "providers": j.get("providers_used"), "cost_usd": j.get("cost_usd"),
                   "emotion_applied": j.get("emotion_applied"), "error": (j.get("error") or "")[:200]}
            if j["status"] == "COMPLETED":
                audio = httpx.get(f"{origin}{j['output_url']}", headers=H).content
                f = out / f"{lang}_{emo}_{jid[:8]}.wav"
                f.write_bytes(audio)
                secs = sum(c["duration_s"] or 0 for c in j["chunks"])
                row.update(audio_s=round(secs, 2), rtf=round(j["elapsed_ms"] / 1000 / max(secs, 0.01), 2), file=str(f))
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
            _ = t0

    print("\n| lang | emotion | status | model@provider | TTFA | total | audio | RTF |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        mp = ",".join(f"{m}@{p}" for m, p in zip(r.get("models") or [], r.get("providers") or []))
        print(f"| {r['lang']} | {r['emotion']} | {r['status']} | {mp or '-'} | {r.get('ttfa_ms') or '-'} ms | "
              f"{r.get('total_ms') or '-'} ms | {r.get('audio_s', '-')} s | {r.get('rtf', '-')} |")
    (out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
