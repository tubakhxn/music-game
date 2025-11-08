# Gesture Music Game

A real-time hand-gesture-controlled music game using OpenCV and MediaPipe Hands.

Features
- Webcam feed with visual overlays
- Detects gestures and maps them to instruments:
  - Fist → Bass drum
  - Open palm → Snare drum
  - Two fingers up → Hi-hat
  - Peace sign → Cymbal crash
  - Thumbs up → Synth lead
- Plays audio samples using `pygame` (with fallback generated tones)
- Toggle "free play" mode with `f` (any gesture triggers in real-time)
- Quit with `q`

New interaction options (added):
- On-screen instrument buttons: the program now shows instrument buttons at the bottom of the video feed. Each button displays the instrument name and a displayed fallback frequency (Hz).
- Mouse click: left-click any button to "tap" the instrument.
- Point-to-tap: make a pointing gesture (index finger extended only) and place the fingertip over a button to trigger it (useful if you want to play by pointing at the screen).

Icons

You can customize the button artwork by creating an `icons/` folder next to `gesture_music_game.py` and adding PNG images (prefer RGBA PNGs so transparency works). Expected filenames:

- `icons/bass.png` — Bass drum icon (used for `fist`)
- `icons/snare.png` — Snare icon (used for `open_palm`)
- `icons/hihat.png` — Hi-hat icon (used for `two_fingers`)
- `icons/cymbal.png` — Cymbal icon (used for `peace`)
- `icons/synth.png` — Synth/piano icon (used for `thumbs_up`)

If an icon is present it will be drawn on the left side of the instrument button; if missing the program falls back to a simple drawn vector icon.

Tip: you can save the image you attached earlier as `icons/bass.png` to get the exact drum graphic you uploaded.

Requirements

Install required Python packages (preferably in a virtual environment):

```powershell
pip install -r requirements.txt
```

Sound files

Create a `sounds` directory next to `gesture_music_game.py` and add the following wav files (optional - the script will generate a fallback tone if missing):

- `bass.wav` — for Bass drum (Fist)
- `snare.wav` — for Snare drum (Open palm)
- `hihat.wav` — for Hi-hat (Two fingers up)
- `cymbal.wav` — for Cymbal crash (Peace sign)
- `synth.wav` — for Synth lead (Thumbs up)

Example folder layout:

```
music game/
├─ gesture_music_game.py
├─ requirements.txt
├─ README.md
└─ sounds/
   ├─ bass.wav
   ├─ snare.wav
   ├─ hihat.wav
   ├─ cymbal.wav
   └─ synth.wav
```

Running

From PowerShell (Windows):

```powershell
python "c:\Users\Tuba Khan\Downloads\music game\gesture_music_game.py"
```

Notes & Troubleshooting
- If you don't have the sound files, the program will play short generated tones instead. For the best experience, add proper drum/synth samples.
- If the camera index `0` is not your webcam, change the `VideoCapture(0)` call in the script to a different index.
- If gesture recognition seems unstable, try improving lighting and keeping your whole hand within view of the camera.

License & Attribution
- Uses MediaPipe (Google) for hand landmark detection and OpenCV for the video feed.

Enjoy! Play around with different samples and tweak thresholds in `gesture_music_game.py` if needed.
