# EchoVoice: Real-Time Conversational Voice Agent & Studio Voice Cloning

EchoVoice is a production-grade, real-time conversational voice agent with Retrieval-Augmented Generation (RAG) and studio-quality voice cloning. Built entirely on free, open-source Hugging Face models with no paid APIs or credit cards required.

---

## Screenshots

All results below come from real hosted inference runs (no mock audio). More screenshots are in [`docs/screenshots/`](docs/screenshots).

| | |
|---|---|
| ![Home](docs/screenshots/01_home_hero.png) **Home** | ![Voice clone in Hindi](docs/screenshots/05_voice_studio_hindi_clone_result.png) **Voice Studio:** a cloned voice speaking Hindi (18 s) |
| ![Models and providers](docs/screenshots/06_voice_studio_models_providers.png) **Models & providers:** live health and latency | ![Indian voices](docs/screenshots/09_indian_voices_hindi_sanskrit_tamil_results.png) **Indian Voices:** Hindi, Sanskrit, Tamil (20 languages) |
| ![Song created](docs/screenshots/16_song_created_bollywood_dance.png) **Song Studio:** a 1-minute Hindi song from lyrics + style | ![Sing in my voice](docs/screenshots/19_song_sing_kannada_result.png) **Sing in my voice & voice swap / cover** |
| ![Voice swap](docs/screenshots/20_song_voice_swap_cover_setup.png) **Voice swap** with a rights-confirmation gate | ![Remix](docs/screenshots/17_song_remix_result.png) **Remix:** vocal/music balance and key change |
| ![API docs](docs/screenshots/22_api_docs_studio_endpoints.png) **REST API** (FastAPI / OpenAPI) | ![Tests](docs/screenshots/23_backend_tests_passing.png) **Backend tests** |

---

## Architecture Overview

```
echovoice/
├── backend/
│   ├── app/
│   │   ├── main.py                  # ASGI app, CORS, routers, rate limiter, lifespan
│   │   ├── api/routes/ (auth, health, voice_profiles, tts_jobs, chat, knowledge, metrics, ws_realtime)
│   │   ├── core/ (config.py, security.py, database.py, rate_limit.py, logging.py)
│   │   ├── models/ (user, voice_profile, tts_job, conversation, document, metric)
│   │   ├── schemas/ (auth, user, common, voice_profile, tts_job)
│   │   ├── services/ (base.py, auth_service.py)
│   │   ├── ai/ (audio, asr, llm, rag, tts, translate)
│   │   ├── workers/ (job_runner.py)
│   │   └── utils/
│   ├── scripts/ (verify_phase1.py)
│   ├── tests/ (conftest.py, test_auth.py, test_health.py)
│   ├── requirements.txt · .env.example
├── pytest.ini
└── README.md
```

---

## Phase 1 Completed: FastAPI Skeleton, Configuration, DB, Auth & Logging

- **Modern Asynchronous Stack:** FastAPI with ASGI lifespan context managers.
- **Config & Model Swapping:** Pydantic v2 `BaseSettings` + Dataclass presets (`youtube_voiceover`, `podcast_warm`, `deep_narrator`, `clean_neutral`).
- **Async Database & ORM:** SQLAlchemy 2.0 with async engine and `aiosqlite` (swappable to PostgreSQL via `DATABASE_URL`).
- **Authentication & Security:** Pure `bcrypt` password hashing (clean and warning-free on Python 3.11+), signed JWT bearer tokens (`PyJWT`), and protected endpoints with OpenAPI Swagger integration.
- **Structured Logging & Telemetry:** Custom logger with `@timed_step` decorator and `timed_block` context manager for profiling latency across the voice pipeline.
- **Rate Limiting:** `slowapi` limiter attached to API routes.

---

## Quickstart

### 1. Local Setup
```bash
# Clone the repository and navigate into backend
cd backend

# Create and activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

### 3. Run Automated Tests
```bash
pytest backend/tests/ -v
```

### 4. Run Phase 1 Verification Script
```bash
python backend/scripts/verify_phase1.py
```

### 5. Launch the Development Server
```bash
uvicorn app.main:app --reload --port 8000
```
Interactive API documentation will be available at:
- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`
- **Health Check:** `http://localhost:8000/health`

---

## Cloud Voice Engine — hosted voice cloning & multilingual TTS (no local models)

The **Cloud Studio** (`/voice-studio`, default tab) clones a voice from 5–30 s of audio and speaks it in
33 languages. All inference runs on remote GPUs; no model weights are downloaded to your machine.
The original studio is preserved under **Classic Studio**.

### Model selection (verified against live hosted APIs, Dec 2026)

| Model | Hosted on | Languages | Emotion control (native) | Notes |
|---|---|---|---|---|
| **Qwen3-TTS 1.7B** (clone) | fal.ai · HF Space `Qwen/Qwen3-TTS` | en zh ja ko fr de es pt ru it | none in clone mode (mirrors reference) | Best similarity for its languages; uses the reference transcript (ICL) when available |
| **Chatterbox Multilingual** | fal.ai · HF Space `ResembleAI/Chatterbox-Multilingual-TTS` | 23 incl. **hi, ar** | `exaggeration` + `cfg_weight` → excited, calm, dramatic, narration… | Broadest coverage |
| **Fun-CosyVoice3** | HF Space `FunAudioLLM/Fun-CosyVoice3-0.5B` | zh en ja ko de es fr it ru | instruct: happy, sad, angry, whisper | Categorical emotions on a cloned voice |
| **IndicF5** (AI4Bharat) | HF Space `ai4bharat/IndicF5` | **hi kn ta te ml mr bn gu pa or as** | none (mirrors reference) | Needs reference transcript (auto-transcribed with cloud Whisper) |

Not integrated, and why: Qwen3-TTS/CosyVoice3/Maya1/IndicF5/XTTS have **no Hugging Face Inference
Provider** mapping (checked via the Hub API), so "HF Inference Providers" cannot serve them; "Romantic" is
not offered because no hosted cloning model has a native control for it. Speed/pitch are post-processing
(WSOLA DSP) because none of these models expose them natively.

### Routing & reliability
`language + emotion → models (catalog.py) → hosts in CLOUD_PROVIDER_ORDER → retry → fallback`.
Quota/outage errors put a host in cooldown (circuit breaker); the UI shows provider health.
Text is chunked by sentence; each finished chunk is playable immediately (time-to-first-audio),
results are cached per chunk, jobs are cancellable (remote request cancelled too), and every
generation is recorded with TTFA, total time, model, host and estimated cost (`/api/v1/cloud/history`, `/usage`).

### Providers & cost
* **HF ZeroGPU Spaces** — free, works without keys but the anonymous quota is only a few generations per day;
  a free `HF_TOKEN` raises it, HF PRO raises it more. Requests can queue (measured: 18–22 s wall time
  for 4–6 s of audio, including queue).
* **fal.ai** (`FAL_KEY`) — paid, warm dedicated GPUs, lowest latency. Qwen3-TTS ≈ $0.09/1k chars,
  Chatterbox ≈ $0.025/1k chars. Speaker embeddings are created once per voice and cached.
* **Free keyless community mirrors** (`hf_space_free`, last in `CLOUD_PROVIDER_ORDER`) — non-ZeroGPU Spaces,
  so no GPU quota and no key: `Wordercom/Qwen3-TTS` (T4), `TGPro1/Chatterbox-Multilingual-TTS` (CPU) and
  `quinoad/Voice-Clone-Multilingual` (XTTS-v2, CPU, non-commercial licence). Measured through the API:
  en 63 s / es 36 s for ~5–6 s of audio (Qwen), hi / ar ≈ 124 s for ~10 s (Chatterbox, CPU).
  They are run by third parties (reference audio is sent to them) and may sleep or disappear at any time.
  No keyless mirror exists for kn/ta/te/ml/mr/bn/gu — those still need the ZeroGPU IndicF5 Space.

### Indian Voices (Voice Studio → Indian Voices)
Ready-made voices (no cloning) for 20 Indian languages incl. **Sanskrit**: Indic Parler-TTS (AI4Bharat,
ZeroGPU mirrors; native pace/pitch/expressiveness via its description prompt), Mithi v1 Flash (ZeroGPU,
11 languages) and **Alpa Sanskrit on a free CPU Space: no key and no quota** (measured ~9 s for 8 s of speech).
If a voice's engine is out of quota, a same-language voice on another engine is used and the UI says so.

### Cloud Song Studio (`/song-studio`)
The original Song Studio needs local torch/scipy (RVC) and is kept under **Classic**. The cloud studio adds:
create a song from lyrics + style (ACE-Step 1.5 / v1, any script), an AI songwriter (idea → lyrics + song),
**sing in your cloned voice in 600+ languages** (OmniVoice Singing) with optional generated backing music,
voice swap / cover (HT-Demucs stems on a free CPU Space → Seed-VC singing conversion → remix),
Sanskrit śloka chanting (Vāgdhenu, meter-aware), stem downloads and a vocals/music/key remixer.
Uploading songs requires confirming you have rights to them; covers use only voices with recorded consent.
GPU models run on ZeroGPU: anonymous quota is a few runs/day, so set a **free** `HF_TOKEN` for regular use.
Stem separation on the free CPU Space is keyless but slow (measured ~20 min under load).

### Run
```bash
cd backend && pip install -r requirements.txt   # light deps for the cloud path
uvicorn app.main:app --port 8000
cd ../frontend && npm install && npm run dev
python scripts/benchmark_cloud_tts.py --voice "My voice" --langs en,hi,kn,ta,te   # real latency benchmark
pytest backend/tests/test_cloud_voice.py
```
Routers whose optional native dependencies (torch, scipy, faiss) cannot load are skipped with a warning
instead of crashing the API. The cloud engine itself only needs numpy, soundfile, httpx and gradio_client.
