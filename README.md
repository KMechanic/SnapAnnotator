# 📸 SnapAnnotator — Day 12

> BuildCored Orcas Challenge | Vision Inference Pipeline on MacBook Air M4

---

## What It Does

Press a key to capture a webcam frame → a local AI model (moondream via ollama) analyzes it → detected objects appear on screen → click or press a number key to ask follow-up questions.

**All inference runs locally on your Mac. No internet needed after setup.**

---

## Hardware Concept: Vision Inference Pipeline

This project mirrors the exact pipeline used in embedded AI hardware:

```
SENSOR → ISP → MEMORY → INFERENCE → ACTION
  ↑         ↑       ↑         ↑          ↑
webcam   OpenCV   NumPy   moondream   display/terminal
```

The same pipeline runs on Jetson Nano, Raspberry Pi + Coral TPU, and every edge AI accelerator. You're building the software version on a laptop.

---

## Setup (do this once)

### 1. Prerequisites

- Python 3.10+ (comes with macOS, check with `python3 --version`)
- [Homebrew](https://brew.sh) installed
- [ollama](https://ollama.com/download) installed

```bash
# Install ollama via Homebrew if you don't have it
brew install ollama

# Pull the moondream vision model (~800 MB, takes a few minutes)
ollama pull moondream
```

### 2. Create virtual environment & install dependencies

```bash
# Clone or download this repo, then:
bash setup.sh
```

This creates a `snapenv/` folder with all Python libraries isolated inside.

### 3. Run the app

Every time you want to run it, in a **new terminal tab**:

```bash
# Terminal Tab 1 — keep ollama running
ollama serve

# Terminal Tab 2 — run the app
source snapenv/bin/activate
python snap_annotator.py
```

---

## Controls

| Key / Action | What happens |
|---|---|
| `SPACE` | Captures current webcam frame and sends to AI |
| `1` – `9` | Ask a follow-up question about object N |
| Click on frame | Ask AI what's at that spot |
| `q` | Quit |

---

## Project Logic — Step by Step

### Step 1: Setup Check
On startup, the app pings `http://localhost:11434/api/tags` to confirm ollama is running and moondream is downloaded. If either is missing, it prints a clear error and exits.

### Step 2: Webcam Loop
OpenCV opens the camera (`VideoCapture(0)`) and continuously reads frames. Each frame is shown in a window. The loop runs at ~30fps until you press `q`.

### Step 3: Frame Capture (SPACE)
When you press SPACE:
- The current frame is saved as a "clean" copy (no HUD text on it)
- It gets resized to max 512px (speeds up inference significantly)
- Converted to base64 (a text encoding of the image bytes)

### Step 4: AI Inference
The base64 image + a carefully structured prompt are sent to moondream via ollama's REST API (`POST /api/generate`). The prompt asks for:
1. A one-sentence scene description
2. A numbered list of 3–6 specific objects

### Step 5: Response Parsing
The AI's text response is parsed with regex to extract just the object names into a Python list `["laptop", "coffee mug", "book"]`. Three fallback strategies handle messy output.

### Step 6: Display
Detected objects appear as a numbered list overlaid on the live webcam feed using `cv2.putText()`.

### Step 7: Follow-up Queries
Pressing `1`–`9` fills a prompt template with the selected object name and sends it back to the AI with the same captured frame. Clicking on the frame sends a prompt with the percentage position of the click.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| `opencv-python` | Webcam access, frame display, drawing |
| `mediapipe 0.10.33` | ML pipeline library (installed, ready to extend) |
| `Pillow` | Image manipulation |
| `requests` | HTTP calls to ollama REST API |
| `ollama + moondream` | Local vision-language model inference |

---

## Common Fixes

| Problem | Fix |
|---|---|
| `moondream not found` | Run `ollama pull moondream` |
| App can't connect to ollama | Run `ollama serve` in another terminal |
| Very slow inference | Already handled — frame is resized to 512px |
| No objects parsed | Raw AI response is printed to terminal for debugging |
| Black screen / no webcam | Check System Preferences → Privacy → Camera |

---

## Shipped Checklist ✅

- [x] Keypress (SPACE) captures a webcam frame
- [x] Model returns a description of the frame
- [x] Detected objects shown on screen (HUD overlay)
- [x] At least one follow-up query works (keys 1–9 + mouse click)
- [x] README filled in

---

*Day 12 of the BuildCored Orcas 30-day challenge*