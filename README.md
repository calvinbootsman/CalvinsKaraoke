# 🎤 Calvin's Karaoke

Welcome to **Calvin's Karaoke**! This is a web app I built that lets you sing your favorite songs, even if an official karaoke track doesn't exist. 

Just find a song on YouTube, add it to your queue, and let the app do the rest. It uses AI to magically strip away the vocals, grabs the synchronized lyrics, and gives you a real-time pitch monitor so you can see if you're actually hitting the notes!

---

## ✨ What makes it cool?

![Singing interface](static/images/pop_up_window.png)

* **Just Paste a Link:** Pop in a YouTube URL and the app downloads the audio automatically.
* **Mix Your Own Tracks:** Because we use AI (Demucs) to separate the vocals and the instruments into different tracks, you can mix exactly how much of each you want! Sometimes when you're singing karaoke, you might just want less of the original vocals without removing them completely to help you stay on track—now you can dial in the perfect mix.
* **Live Pitch Feedback:** It extracts the exact pitch of the original singer and puts it on screen. As you sing into your mic, you'll see your own pitch line right next to it so you can see how well you're doing. 
* **Auto-Synced Lyrics:** It fetches `.lrc` lyrics from multiple providers, checks them against a Whisper transcription of the isolated vocals, and automatically applies a timing offset when needed so the words line up with the music.
* **Dual-Screen Friendly:** You can pop out the actual karaoke player into its own window. This is perfect for putting the lyrics on a TV while you manage the queue on your laptop.
* **No Waiting Around:** New YouTube links download and process in the background with live progress bars, so you can keep playing songs from your library while you wait.

---

## 🚀 How to set it up

**What you need:** Python 3.10 or newer. *(Highly recommended: An NVIDIA GPU with CUDA—Demucs, Whisper, and `torchcrepe` are much slower on CPU! You may also need `ffmpeg` installed and on your `PATH` for audio processing.)*

**1. Download the app**
```bash
git clone https://github.com/calvinbootsman/CalvinsKaraoke.git
cd CalvinsKaraoke
```

**2. Create a virtual environment and install requirements**
*(Note: If you have an NVIDIA GPU, install PyTorch with CUDA support first!)*
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install streamlit-keyup pandas
```
*(Note: `streamlit-keyup` and `pandas` are used by the app even though `st-keyup` is currently commented out in `requirements.txt`. Synced lyrics support is vendored directly under `src/calvinskaraoke/libs/syncedlyrics`.)*

**3. Start it up!**
Run this command from the **repository root** (important because the app reads and writes `./data/music` and `./data/separated` relative to the working directory):

```bash
streamlit run src/calvinskaraoke/app.py --server.port 2000
```

On Windows PowerShell, without activating the virtual environment first:
```powershell
.\.venv\Scripts\python.exe -m streamlit run src/calvinskaraoke/app.py --server.port 2000
```

Then open **http://localhost:2000** in your browser. *(You can omit `--server.port 2000` to use Streamlit's default port `8501`. The built-in CORS media server starts automatically—you no longer need a separate `cors_server.py` terminal!)*

### FFmpeg on Windows

Both FFmpeg and FFprobe must be available to the running app and its Demucs child
process. If you installed FFmpeg or changed PATH while VS Code was open, restart
**all VS Code windows** and the app: an existing process keeps its old environment.
The app also detects Gyan FFmpeg installations under the current user's WinGet
packages directory when PATH is missing either tool.

For other installations, set **CALVINSKARAOKE_FFMPEG_LOCATION** to the directory
containing both executables (or to the FFmpeg executable itself) before launching
the app. In PowerShell:

    $env:CALVINSKARAOKE_FFMPEG_LOCATION = 'C:\Tools\ffmpeg\bin'

An unsupported-codec error followed by “FFmpeg is not installed” means Demucs's
native reader could not decode the source and could not launch its FFmpeg fallback.
It does not mean the Hugging Face authentication warning caused the failure.

### Persistent model storage

Models are downloaded on first use and reused across restarts. By default, new
downloads go under the repository's ignored [data/models](data/models/) directory:

- Hugging Face/Demucs models: [data/models/huggingface](data/models/huggingface/).
- PyTorch Hub models used by older Demucs versions: [data/models/torch](data/models/torch/).
- Whisper lyric-alignment models: [data/models/whisper](data/models/whisper/).

To share a cache between checkouts or store models on another disk, set
**CALVINSKARAOKE_MODEL_DIR** before starting the app. In PowerShell:

    $env:CALVINSKARAOKE_MODEL_DIR = 'D:\KaraokeModels'

Existing **HF_HOME**, **HF_HUB_CACHE**, and **TORCH_HOME** settings are respected.
The app does not move previously downloaded models: keep those settings pointed
at your existing caches to reuse them, or allow a first download into the new
location. Whisper now uses the configured model directory; its previous cache
is not migrated automatically. Model caching is not a guarantee of fully offline
operation: libraries may still check the Hub for metadata or updates.

The **HF_TOKEN** warning is optional for public models. You can set a Hugging Face
read token in your environment for higher download rate limits; never put tokens
in source code or commit them. Set environment variables before launching the app
and restart it after changing them.

> **VS Code tip:** `.vscode/launch.json` runs the currently open file with Streamlit on port `2000`. Open `src/calvinskaraoke/app.py` before launching the **Python:Streamlit** debug configuration.

---

## 🎮 How to use it

1. **Add Songs:** Paste a YouTube video URL at the top of the page and click **Process**. Progress bars appear while the app downloads the audio, separates stems (`vocals.mp3` / `no_vocals.mp3`), extracts pitch (`pitch.csv`), and fetches/aligns lyrics (`song.lrc`).
2. **Manage Your Library:** Under **Saved music**, use the live fuzzy search box and expand any song to:
   * Edit and save the song title (renames its folder under `data/music/`).
   * Search for alternative lyrics, preview them in the inline lyric player, shift timing with the **Lyrics Offset** slider, and save your changes.
   * Check file status for stems, `pitch.csv`, and `song.lrc`, and click **Reprocess** to regenerate any missing file.
   * Click **Add to queue**.
3. **Queue it up:** In the **Song queue** panel on the right, drag and drop songs to reorder them, or use **↑**, **↓**, and **Remove**.
4. **Sing!:** Use **Play / Pause**, **Stop**, and **Next Song** under **Playback controls**. Adjust **Instrumental Volume**, **Vocals Volume**, **Tick Threshold** (pitch confidence), and the seek bar directly in the player. Allow pop-ups and microphone access in your browser so the pop-out Karaoke Window can open and capture your pitch.

### Microphone devices and distorted audio on Windows

Open the **gear icon → Audio & Diagnostics** to select **Microphone Input** and
**Speaker / Headphone Output**. These devices are on the computer running the app.
Use **Refresh** after connecting a device. The **Vocal Console** has the app's own
effects, independent of Windows enhancements.

Windows defaults to **WASAPI Shared**, with 512-sample callback buffers and a
microphone cushion for device batching and scheduling jitter. **WASAPI Exclusive
low-latency mode** remains an opt-in option. If xruns or bridge underflows/overflows
keep increasing across consecutive checks, the engine automatically switches from
exclusive to shared mode, then increases shared buffers to 1024 and 2048 samples
as needed. Startup transients and isolated glitches do not trigger a restart.
Recovery runs outside the audio callbacks, also in the dedicated audio worker.

Recovery can briefly interrupt sound and increases monitoring latency, but keeps
the song position, selected devices, volume, and effects. The diagnostics message
reports a recovery or warns if dropouts persist at the largest buffer. Counters
restart when streams reopen. Changing a device or the Exclusive setting resets
the recovery policy; a full app restart restores the shared-mode default.

For troubleshooting, stop the song, use headphones, set Mic to 100% or lower, and
disable all Vocal Console effects (Voice FX **Normal**, **Radio Off**, effect
sliders at zero). If the same microphone sounds clean in Windows Sound Recorder
with the karaoke app closed, but the app's dropout counters keep rising, the issue
is in the real-time audio path rather than simply Windows sound enhancements.

---

## 🛠️ Nerd Stuff (How it works under the hood)

* **The UI:** Streamlit (`src/calvinskaraoke/app.py` and `src/calvinskaraoke/ui/`) for controls, paired with a vanilla HTML/JS pop-out player (`src/calvinskaraoke/templates/player.html`, `src/calvinskaraoke/templates/bridge.html`, and `static/js/shared_lyrics.js`).
* **Built-in Media Server:** `src/calvinskaraoke/core/server.py` starts a background `ThreadingHTTPServer` on `127.0.0.1` (random open port) to serve `data/music/` with CORS headers and HTTP byte-range support—no separate server process required.
* **The Brains:** Uses `yt-dlp` to download, `demucs` (`mdx_extra`) to separate stems, `torchcrepe` to extract pitch, and `openai-whisper` (`base`) + the vendored `syncedlyrics` library (`src/calvinskaraoke/libs/syncedlyrics`) to pick and auto-offset lyrics.
* **The Bridge:** The Streamlit control UI and pop-out karaoke window communicate via HTML5 `BroadcastChannel`, `postMessage`, and `localStorage`.
* **Data Layout:** Processed songs live in `data/music/<song>/` (`source.*`, `vocals.mp3`, `no_vocals.mp3`, `pitch.csv`, `song.lrc`), and Demucs working output goes to `data/separated/`. Both are gitignored.
* **Debugging:** Flip `DEBUG_ENABLED = True` in `src/calvinskaraoke/config.py` to show the playback debug expander.

---
*Made with ❤️ for karaoke nights.*
