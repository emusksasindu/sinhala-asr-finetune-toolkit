# Sinhala Voice Dataset Recorder

Interactive CLI for building a **Sinhala + English software-engineering voice dataset**. Designed for fine-tuning speech models that transcribe coding prompts quickly, with natural code-switching (Sinhala sentences with English technical terms).

Progress is saved continuously in `meta.json`, so you can stop and resume at any time.

## Prerequisites

- [Conda](https://docs.conda.io/en/latest/miniconda.html) (Miniconda or Anaconda)
- A working microphone
- [Cursor CLI](https://cursor.com) with the `agent` command (optional, for AI-generated sentences)

## Conda Environment Setup

Create the environment from the project root:

```bash
cd sinhala-asr-finetune-toolkit
conda env create -f environment.yml
```

Activate it before running any project commands:

```bash
conda activate finetune
```

#### PowerShell: `Run 'conda init' before 'conda activate'`

If `conda activate` fails in PowerShell, run this **once**:

```powershell
conda init powershell
```

Then **close and reopen** the terminal (or restart VS Code / Cursor), and run:

```powershell
conda activate finetune
```

**Immediate workaround** (no init required):

```powershell
conda run --no-capture-output -n finetune python -u -m dataset_recorder record
```

`--no-capture-output` keeps the terminal interactive. `-u` shows output immediately.

If startup seems stuck, the Cursor agent may be generating sentences (up to ~90s). Use offline mode:

```powershell
conda run --no-capture-output -n finetune python -u -m dataset_recorder record --no-agent
```

Verify the installation:

```bash
python -m dataset_recorder status
```

### Update or recreate the environment

Update packages after `environment.yml` changes:

```bash
conda env update -f environment.yml --prune
```

Remove and recreate from scratch:

```bash
conda env remove -n finetune
conda env create -f environment.yml
```

### Run without activating

```powershell
conda run --no-capture-output -n finetune python -u -m dataset_recorder status
```

## Quick Start

```bash
conda activate finetune
cd sinhala-asr-finetune-toolkit
python -m dataset_recorder record-gui
```

For better Sinhala text rendering on Windows, prefer the **Tkinter GUI** instead of PowerShell:

```powershell
conda run --no-capture-output -n finetune python -m dataset_recorder record-gui
```

Or:

```powershell
python record_gui.py
```

Terminal mode (if you prefer CLI):

```bash
python -m dataset_recorder record
```

Recording flow:

1. A Sinhala sentence and English meaning are shown
2. Press **Start Recording** (or `Enter`)
3. Speak the sentence into your microphone
4. Press **Stop & Save** (or `Enter` again) to save the clip and move to the next sentence

### Controls

| Key / Button | Action |
|-----|--------|
| `Enter` / Start Recording | Start recording / save clip |
| `s` / Skip | Skip the current sentence |
| `q` / Quit & Save | Quit and save progress |

## Commands

```bash
# Start or continue recording
python -m dataset_recorder record

# Show progress
python -m dataset_recorder status

# Pre-generate sentences into the queue (no recording)
python -m dataset_recorder prefill --count 16

# Export metadata to CSV for training pipelines
python -m dataset_recorder export-csv

# Set a recording goal (hours)
python -m dataset_recorder record --target-hours 5

# Offline mode (bundled seed sentences only, no Cursor agent)
python -m dataset_recorder record --no-agent
```

Alternative entry point:

```bash
python record.py record
```

## Cursor Agent (Sentence Generation)

By default, the tool generates **software-engineering prompt sentences** using the Cursor headless agent (`agent -p`). Sentences are created in batches and queued so recording stays fast.

The agent runs in an isolated sandbox at `data/.agent_workspace/` and is instructed **not** to read or explore your project files.

Log in to the agent CLI if needed:

```bash
agent login
```

If the agent is unavailable, the tool falls back to bundled sentences in `dataset_recorder/seed_sentences.json`.

## Dataset Layout

```
data/
├── meta.json              # Progress, queue, and session state
├── dataset.json           # All recording metadata
├── dataset.csv            # Created by export-csv
├── clips/
│   ├── clip_0001.wav      # 16 kHz mono WAV
│   └── ...
└── .agent_workspace/      # Isolated Cursor agent sandbox
```

Each recording entry includes:

- `transcript` — spoken Sinhala text (with English technical terms)
- `translation` — English meaning
- `duration_sec` — clip length
- `audio_file` — path to the WAV file

## Audio Format

All clips are saved as:

- **WAV**, 16 kHz, mono, 16-bit PCM
- Target length: **3–10 seconds** per clip
- Recommended total: **2–5+ hours** of speech

## Pip Alternative

If you prefer pip over conda:

```bash
pip install -r requirements.txt
```

Conda is recommended on Windows because `portaudio` and `libsndfile` are installed automatically for microphone and WAV support.

## Troubleshooting

**Microphone not working**

- Check Windows sound input settings
- Ensure `portaudio` is installed (included in the conda environment)

**Sinhala text not displaying correctly**

PowerShell’s default font often cannot render Sinhala. The app saves each prompt to `data/current_sentence.txt` — open that file in **Notepad** for clear Sinhala text.

```powershell
conda run --no-capture-output -n finetune python -u -m dataset_recorder record --open-prompt
```

`--open-prompt` auto-opens Notepad on Windows for each sentence.

Or fix the terminal font:
- Use **Windows Terminal** (not legacy PowerShell)
- Settings → Profile → Appearance → Font → **Nirmala UI** or **Iskoola Pota**

**Cursor agent errors**

- Run `agent login`
- Use `--no-agent` for offline recording with seed sentences
- Pre-fill the queue: `python -m dataset_recorder prefill --count 16`

## Fine-tune Whisper Small (LoRA)

Your recorded dataset (`data/dataset.json` + `data/clips/`) can be used to fine-tune **Whisper Small** for Sinhala SWE speech-to-text.

### 1. Install training dependencies

```powershell
conda activate finetune
pip install -r requirements-train.txt
```

For 8GB GPU (GTX 3050), default is **fp16 LoRA** (no bitsandbytes needed on Windows).

### 2. Prepare train/val splits

```powershell
python -m whisper_train prepare
```

### 3. Train LoRA adapter

```powershell
python -m whisper_train train --epochs 6 --batch-size 2 --grad-accum 8
```

### 4. Merge adapter + export for fast inference

```powershell
python -m whisper_train merge
python -m whisper_train export-ct2
```

Or run everything in one command:

```powershell
python -m whisper_train pipeline --epochs 6
```

Output:
- `models/whisper-si-swe/lora_adapter` — LoRA weights
- `models/whisper-si-swe/merged` — Hugging Face merged model
- `models/whisper-si-swe/ct2` — CTranslate2 model for **faster-whisper**

### 5. Test transcription

```powershell
python -m whisper_train transcribe data/clips/clip_0001.wav --backend ct2
```

### Notes

- With ~7 minutes of audio, the model may overfit — good for testing your voice, but record more for better generalization.
- Labels use the **Sinhala `transcript`** column (not English translation).
- Monitor training: `tensorboard --logdir models/whisper-si-swe`

## Project Structure

```
finetune/
├── environment.yml        # Conda environment definition
├── requirements.txt       # Pip dependencies
├── record.py              # CLI entry point
├── dataset_recorder/      # Application package
│   ├── cli.py
│   ├── record.py
│   ├── sentences.py
│   ├── audio.py
│   └── seed_sentences.json
├── train_whisper.py       # Whisper training entry point
├── whisper_train/         # LoRA train + CT2 export
├── requirements-train.txt # Training dependencies
└── data/                  # Generated dataset (created on first run)
```
