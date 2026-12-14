# Aria Stacking Trainer

**Meta Project Aria Gen 2 glasses as a hands-on trainer for stacking objects.**

The person wearing the glasses stacks three items on a working area. The system watches through the glasses' camera and tells them, **on screen and through the glasses' speaker**, whether each step is right:

- the **largest** item must go at the bottom, the **middle-sized** one on it, and the **smallest** on top;
- every placement is checked: *"Good."* or *"Wrong. The small item must go on the medium item, not the large item. Please take it off."*;
- a warning (*"Stop…"*) can come **before** a wrong placement, when the wearer's hand, holding an item, moves over the wrong one;
- when the stack is correct: *"Well done. The stack is complete."*

Everything runs live on an **NVIDIA Jetson Orin NX** connected to the glasses by USB. No cloud service is needed.

---

## Demo


https://github.com/user-attachments/assets/6008a8ff-b89b-4a00-aad8-d1f0e4df38fc


## Poster

Workshop poster (Embodied AI & Robotics Workshop 2026)

<img width="3722" height="5263" alt="aria-stacking-poster" src="https://github.com/user-attachments/assets/5406261d-f9ae-4b17-aa9e-c9727b34071f" />




## Contents

1. [How it works](#1-how-it-works)
2. [Hardware and software](#2-hardware-and-software)
3. [Setup from scratch](#3-setup-from-scratch)
4. [Connecting the glasses](#4-connecting-the-glasses)
5. [Running the trainer](#5-running-the-trainer)
6. [Recording, downloading and replaying](#6-recording-downloading-and-replaying)
7. [Project structure](#7-project-structure)
8. [Troubleshooting](#8-troubleshooting)
9. [Problems solved during development](#9-problems-solved-during-development)
10. [Known limitations and possible improvements](#10-known-limitations-and-possible-improvements)
11. [Advanced use cases for Aria glasses](#11-advanced-use-cases-for-aria-glasses)
12. [Demo checklist](#12-demo-checklist)
13. [References](#13-references)

---

## 1. How it works

```
Aria Gen 2 glasses ──USB──► Jetson Orin NX ──────────────────────────────────────────┐
  RGB camera (live)          stack_assistant.py                                       │
  hand tracking (21 points)    ├─ sheet_detect.py   finds and locks the working area   │
  head tracking (VIO)          ├─ stack_tracker.py  identifies items, checks the stack │
  eye gaze (optional)          ├─ world_box.py      keeps the area fixed in 3D         │
                               ├─ gaze_aim.py       "point at the middle item" set-up  │
  speaker  ◄── spoken feedback └─ screen: video with outlines, labels, hand skeleton ◄─┘
```

**Step by step:**

1. **Working area.** A dark sheet (cloth) lies on the desk with the three items on it, apart. The program finds the items first (bright shapes) and then the sheet around them (the dark colour surrounding the items, up to its edges). It works whether the sheet looks black or grey and ignores clutter elsewhere on the desk.
2. **Confirmation by pointing.** The wearer points their index finger at the **middle item** for 2 seconds; hand tracking places the fingertip in the image. The program says *"Got it"* and **locks** the working area. The pointed item must lie between the other two, so a stray hand or a phone doesn't count.
3. **Locked in 3D.** Using the glasses' head tracking (VIO), the corners of the sheet are fixed on the desk in 3D. The desk height is measured by seeing the three items from two head positions a few cm apart. After that, the area is never searched for again: it stays put however the head moves.
4. **Learning the items.** Each item's footprint is measured on the desk in **cm²** and the items are ranked large / medium / small. Each item's look (colour) is learned too, so it can be recognised after it is moved.
5. **Checking every move.** Items are followed from frame to frame by look, size and position. When two items form one shape, the program decides which is on top. It looks at which one is fully visible, which one was carried (it disappeared first), and whether a carried item came to rest on a hidden one. A placement is correct only if the item goes on **the next bigger** item, so a stack can also be built as *small on medium*, then that pair onto *large*.
6. **Feedback.** Spoken through the glasses (`render_tts`) and shown on screen: a red **ERROR** banner until it is fixed, a green **STACK COMPLETE** banner at the end.

If two items are within 15% in size, the program warns that the order may be wrong. Pressing **S** swaps them, and the confirmed order (by colour) is remembered for next time in `~/aria_stacking/item_order.json`.

---

## 2. Hardware and software

| Item | Used here |
|---|---|
| Glasses | Meta Project Aria **Gen 2** (paired with the **Aria Companion App** on a phone) |
| Computer | NVIDIA **Jetson Orin NX** (Ubuntu, Python 3.10). Any Linux PC with Python 3.10–3.12 should work |
| Cable | **USB-C to USB-C data cable**. A USB-C to USB-A cable does **not** work (see Troubleshooting) |
| Working area | A **dark, matte sheet** about 60 × 45 cm or larger, on a light desk |
| Items | Three box-like items of clearly different sizes, and ideally clearly different colours |
| Software | Aria Client SDK (`projectaria-client-sdk`), Project Aria Tools (`projectaria-tools`), OpenCV, NumPy |

Meta's quick start requires: charged Aria Gen 2 glasses paired with the Companion App, a USB cable to the computer, and Python 3.10–3.12.

---

## 3. Setup from scratch

### 3.1 Pair the glasses with the Companion App
Install the **Aria Companion App** on your phone, sign in with your Aria research account and pair the glasses. If the app says the glasses are *"paired with a different user account"*, they must first be unpaired from that account (or factory-reset) before you can pair them.

### 3.2 Create a Python environment and install the SDK
Do **not** install into a Conda base environment. Run `conda deactivate` first if Conda is active.

```bash
python3 -m venv $HOME/projectaria_gen2_python_env
source $HOME/projectaria_gen2_python_env/bin/activate
python3 -m pip install --upgrade pip
pip install projectaria-client-sdk          # Aria Client SDK + aria_gen2 command-line tool
pip install 'projectaria-tools[all]'        # reads .vrs recordings and calibration
pip install opencv-python numpy
```
This follows Meta's Quick Start and Project Aria Tools installation pages (see References). Meta recommends installing both inside a virtual environment.

To activate the environment automatically in every new terminal:
```bash
echo "source ~/projectaria_gen2_python_env/bin/activate" >> ~/.bashrc
```

Optional: Meta's example scripts (they go into `~/Downloads/projectaria_client_sdk_samples_gen2`):
```bash
python -m aria.extract_sdk_samples --output ~/Downloads/
```

### 3.3 Configure the computer
```bash
aria_doctor
```
`aria_doctor` configures the computer for the glasses (ports, USB networking, internet access). Run it after installing the SDK, after a restart, or whenever the glasses are not detected.

### 3.4 Authenticate (pair) the computer with the glasses
Connect the glasses by USB, then:
```bash
aria_gen2 auth pair          # approve the request in the Companion App
aria_gen2 auth check
```
Pairing is needed once per glasses-and-computer pair; every other SDK command fails without it. `aria_gen2 auth check` shows the status at any time.
Use `aria_gen2 auth pair`, not `aria auth pair`, which is the Gen 1 tool.

### 3.5 Get this project
```bash
git clone <this-repository-url> ~/aria_stacking
cd ~/aria_stacking
pip install -r requirements.txt
```

### 3.6 Give the program a calibration recording
The hand skeleton and gaze need the glasses' camera calibration. The program reads it from the **newest `.vrs` recording** in `~/aria_stacking/recordings/`. Make one short recording with the Companion App and download it (section 6). Any recording from the same glasses works.

---

## 4. Connecting the glasses

### 4.1 USB (recommended)
- Use a **USB-C to USB-C data cable** into the computer's USB-C port.
- Check the connection:
  ```bash
  ip -br link | grep aria          # expect: aria2_usb2  UP
  aria_gen2 device list            # expect: your serial number, e.g. <your-serial>
  ```
- The glasses get an address like `10.x.x.x` over USB. It can change after replugging. If a command can't find the glasses, add `--device-ip 10.x.x.x`.

### 4.2 Wi-Fi (backup)
- Glasses and computer on the same network. The glasses' IP address is shown in the Companion App.
- Add `--device-ip <glasses-ip>` to `aria_gen2` commands, and `--interface wifi_sta` to the trainer.
- Large downloads over Wi-Fi often fail. Use USB for downloads.

### 4.3 The computer's clock
The Orin has no clock battery. Without internet it boots in **1970**, and the glasses then reject its certificates (error **980**). Check with `date`, and if needed:
```bash
sudo date -s "2026-12-03 10:00"
```

---

## 5. Running the trainer

```bash
source ~/projectaria_gen2_python_env/bin/activate
cd ~/aria_stacking/size_version
python stack_assistant.py --save ~/aria_stacking/videos/run1
```

**Don't** press "stream" in the Companion App; the program starts the stream itself. The glasses cannot record and stream at the same time.

### What the wearer does
1. Put the three items **apart** on the dark sheet and look at them.
2. When asked, **point the index finger at the middle item for 2 seconds** (a green ring fills up).
3. Move the head a little sideways (5–10 cm), so the desk height can be measured.
4. Wait for **"Ready…"**. The screen shows `sheet LOCKED IN 3D` and labels LARGE / MEDIUM / SMALL.
5. Stack the items and follow the spoken feedback.

### Keys (click the video window first)
| Key | Action |
|---|---|
| `q` | quit (wait for "Saved …") |
| `r` | restart: lay the items apart again |
| `s` | swap the two items closest in size, if the ranking is wrong |

**Stop with `q` or a single Ctrl+C**, then wait for the event list. Pressing Ctrl+C repeatedly leaves the stream running and the next start fails (see Troubleshooting).

### Options
| Option | Meaning |
|---|---|
| `--save <path/name>` | save `name_raw.avi` (plain camera) and `name_annotated.avi` (with drawings) |
| `--replay <file.vrs \| export folder \| .avi>` | run on a recording instead of live |
| `--vio <file_vio.json>` | head tracking for an exported folder (section 6.3) |
| `--area sheet\|marker` | working area: dark sheet (default) or a box drawn with a marker |
| `--confirm point\|gaze` | confirm the middle item by pointing (default) or by looking |
| `--no-gaze` | skip the confirmation step and lock automatically |
| `--no-3d` | don't use head tracking |
| `--interface wifi_sta` | stream over Wi-Fi |
| `--profile-name <name>` | streaming profile (default `profile9`) |
| `--no-window` | no video window (e.g. over SSH) |

### On-screen status line
It shows the working-area state (`sheet LOCKED IN 3D`, `sheet LOCKED`, `sheet found - not locked yet`) and the processing speed, for example `9.6 fps (55 ms/frame)`.

### Spoken messages
| Event | Spoken |
|---|---|
| set-up | "Point at the middle item for two seconds." / "Got it." |
| items learned | "Ready. The red item is large, the grey item is medium, the white item is small. …" |
| correct placement | "Good." |
| wrong placement | "Wrong. The small item must go on the medium item, not the large item. Please take it off." |
| about to make a mistake | "Stop. The large item is bigger than the small item." |
| finished | "Well done. The stack is complete." |

---

## 6. Recording, downloading and replaying

### 6.1 Record
Record with the Companion App (stop the trainer first). Recordings are saved as `.vrs` files on the glasses and include the RGB camera, the 4 SLAM cameras, the eye cameras, hand tracking, eye gaze, head tracking (VIO), IMUs and more.

### 6.2 Download
```bash
aria_gen2 recording list
aria_gen2 recording download -u <UUID> -o ~/aria_stacking/recordings
```
`-o` takes a **folder**; the file name is chosen automatically.

### 6.3 Replay and export
```bash
# replay a recording directly (reads head tracking and gaze from the .vrs)
python stack_assistant.py --replay ~/aria_stacking/recordings/<file>.vrs --save ~/aria_stacking/videos/replay1

# unpack a recording into plain files (images, calibration, hands, gaze), e.g. for sharing
python ~/aria_stacking/export_vrs.py ~/aria_stacking/recordings/<file>.vrs
python ~/aria_stacking/export_vio.py ~/aria_stacking/recordings/<file>.vrs
python stack_assistant.py --replay ~/aria_stacking/recordings/<file>_export \
       --vio ~/aria_stacking/recordings/<file>_vio.json
```

### 6.4 View
```bash
aria_rerun_viewer --vrs ~/aria_stacking/recordings/<file>.vrs   # all sensors
xdg-open ~/aria_stacking/videos/run1_annotated.avi
```

---

## 7. Project structure

```
aria_stacking/
├── README.md
├── requirements.txt
├── .gitignore
├── export_vrs.py            unpack a .vrs: RGB + SLAM images, calibration, hands, gaze
├── export_vio.py            unpack the head-tracking (VIO) track as JSON
├── size_version/            ← CURRENT trainer
│   ├── stack_assistant.py   main program: streaming, display, speech, set-up flow
│   ├── sheet_detect.py      dark-sheet working area: find, confirm, lock (2D/3D)
│   ├── stack_detect.py      marker-box working area + shared image helpers
│   ├── stack_tracker.py     item identity, ranking, placement/removal logic, errors
│   ├── gaze_aim.py          "point / look at the middle item" confirmation
│   ├── world_box.py         fixes the working area in 3D using head tracking
│   ├── aria_geom.py         Aria fisheye camera model and stereo geometry (no SDK needed)
│   └── sim_test.py          offline tests from a photo of the desk
├── colour_version/          first version (green/white/teal items recognised by colour)
├── tools/vrs_to_mp4.py      convert the RGB stream of a recording to MP4
├── recordings/              .vrs files (not in git)
└── videos/                  saved test videos (not in git)
```

---

## 8. Troubleshooting

### Installation and connection
| Problem | Fix |
|---|---|
| `aria_gen2: command not found` / `No module named ...` | Activate the environment: `source ~/projectaria_gen2_python_env/bin/activate` |
| SDK installed into Miniconda instead of the venv | `conda deactivate`, delete and recreate the venv with `/usr/bin/python3 -m venv ...` |
| `No module named 'cv2'`, the prompt shows `sh-5.3$` and paths like `/app/lib/python3.14` | You are in a sandboxed (Flatpak) terminal, e.g. inside an editor. Open a normal terminal (Ctrl+Alt+T), or run `flatpak-spawn --host bash` |
| `No devices found` | Glasses on? **C-to-C** data cable? Run `aria_doctor`, replug, then `aria_gen2 device list`; add `--device-ip 10.x.x.x` |
| `lsusb -t` shows the glasses at **12M** with only `cdc_acm` | Wrong cable (C-to-A): it only gives a slow serial link. Use USB-C to USB-C |
| No `aria2_usb2` network interface | Replug, run `aria_doctor`, check `sudo dmesg \| tail` for `cdc_ncm` |
| "Glasses are paired with a different user account" | Unpair them from that account in its Companion App, or factory-reset, then pair again |
| Error **980** / certificates rejected, even after approving on the phone | The computer's clock is wrong (1970): `sudo date -s "YYYY-MM-DD HH:MM"` |
| `aria auth pair` fails | That is the Gen 1 tool; use `aria_gen2 auth pair` |
| Download over Wi-Fi stops with `INTERNAL_ERROR` | Use USB |

### Streaming
| Problem | Fix |
|---|---|
| `RuntimeError: (7) User session already started` | A stream or recording is still running: `pkill -f stack_assistant.py; aria_gen2 streaming stop`, and stop any recording in the app. The program also retries once by itself |
| `Address already in use` (port 6768) | An old program is still running: `pkill -f stack_assistant.py`, wait 2 s, start again |
| `couldn't read cert file` | Start the stream (`start_streaming`) before creating the receiver. The program already does this. Otherwise `aria_gen2 streaming stop` and retry |
| `privacy switch set to ON` | Turn the privacy switch on the glasses off |
| No sound | Turn up the glasses' volume; check for `TTS failed` in the terminal |
| Saved video won't open | The program was killed. Stop with `q` or a single Ctrl+C. Videos are saved as MJPG `.avi` so they survive most stops |
| Today's recording isn't in `recording list` | The trainer only streams, it doesn't record. Record separately in the Companion App |

### Detection
| Problem | Fix |
|---|---|
| Sheet not found / `sheet not seen` | More light; a clear desk around the sheet; the whole sheet in view; the items clearly brighter than the sheet |
| Sheet never locks in 3D | Move the head sideways 5–10 cm while looking at the items |
| No confirmation when pointing | Use the **index finger**, keep it still on the middle item for 2 s, keep the hand fully in view |
| Wrong item picked by pointing | Press `r` and point again; the pointed item must be between the other two |
| Medium and small ranked the wrong way round | Press `s` once; the order is remembered |
| "Eye gaze not available" | Eye tracking needs calibrating for each wearer in the Companion App; the default `--confirm point` doesn't need it |
| Low frame rate | Check the `ms/frame` on screen. If it is ~50 ms but the rate is ~5 fps, image decoding is the limit: try a streaming profile with a smaller RGB image |
| `Singular matrix` crash | Fixed: update `world_box.py` |

---

## 9. Problems solved during development

| # | Problem | Cause | Solution |
|---|---|---|---|
| 1 | Colour-only detection failed under warm or dim light | Fixed colour ranges | White balance with adaptive gains; later **colour-independent** detection (size + look) |
| 2 | Recordings broke the drawn boxes when testing | Testing on annotated videos | Always save and test on plain `_raw` videos |
| 3 | The notebook was lost when covered | Strict shape filters | Lower fill threshold, memory of hidden items |
| 4 | Cert crash at start | Receiver created before the stream | `start_streaming()` first, then the receiver |
| 5 | MP4 unreadable after a stop | MP4 needs finalising | Save as MJPG `.avi` |
| 6 | Error 980 | Orin clock in 1970 | Set the date |
| 7 | "Stack complete" when nothing was stacked | Missing items assumed to be stacked | Placements need visual evidence; all three seen apart = nothing stacked; "complete" must be confirmed |
| 8 | Medium-on-small accepted | Couldn't tell which item was on top | Decide by which item is fully visible and which was carried; peeking items count |
| 9 | Small-on-large accepted as correct | Rule "any bigger item" | Rule: only on **the next bigger** item |
| 10 | Complete stack not recognised | Slow removal detection, flickering frames | Removal when the item shows up elsewhere; evidence that builds up and fades slowly |
| 11 | Desk edge + marker line wrapped all items into one shape | Outer contours only | Nested contours; ignore big rings |
| 12 | A large item placed on a hidden pair went unnoticed | No visible reference | Detect an item carried more than its width and coming to rest |
| 13 | Working area (cable, marker) found unreliably | Cables, shadows and grain look like lines | Lock the area once; later **fix it in 3D with head tracking** (within ~1 px of the line) |
| 14 | Medium/small near-tie in size | Visible sides inflate the footprint at an angle | Sizes in cm² on the desk, averaged; S key; remembered order by colour |
| 15 | Eye tracking unreliable | Needs per-wearer calibration | Confirmation by **pointing** (hand tracking) |
| 16 | `Singular matrix` crash, slow frames | Per-point Newton solve at the lens edge | Pixel → ray lookup table built once |
| 17 | Dark sheet looked grey; clutter confused with it | "Anything dark" search | Find the sheet **from the items outwards**, stop at edges, lock only on a clean view |
| 18 | Wrong desk height (0.17 m) | Triangulating cut-off sheet corners with little head movement | Triangulate the **items**; need ≥ 6 cm head movement; reject implausible heights |
| 19 | Hand hid the touched item; a phone counted as an item | Occlusion; bright things off the sheet | Remember items for 3 s; only shapes on the sheet count; pointed item must be the middle one |
| 20 | Lag between video and hand movement | Heavy per-frame work | Sizes only while learning, white balance every 10 frames, fps shown on screen |

---

## 10. Known limitations and possible improvements

**Current limitations**
- **Footprint, not volume.** Ranking uses the area seen on the desk; tall items look bigger at an angle. Items close in size (within ~15%) may need the S key.
- **Items that look alike** (e.g. all white) are told apart mainly by size and position, which is less reliable than colour.
- **Off-sheet placements** are not reported: an item put down off the sheet counts as still being held.
- **Alerts lag** about 1–2 s behind a placement (evidence is collected to avoid false alarms). "Stop" warnings come earlier, from hand tracking.
- **Frame rate** on the Orin may be limited by decoding the full 2560 × 1920 RGB image.
- **Eye tracking** needs per-wearer calibration and is not used by default.
- **Lighting:** dim rooms make items and sheet harder to separate.

**Possible improvements**
1. **Item heights and volume** from head tracking: triangulate the top of each item, so items are ranked by real volume, not footprint.
2. **A learned segmentation model** (e.g. FastSAM / YOLO-seg / SAM 2, accelerated with TensorRT on the Orin) to outline each item, including when stacked.
3. **Depth from the SLAM cameras** (stereo) to measure stack height directly. This was tested; it was too patchy on a plain desk and needs a better stereo matcher.
4. **A smaller RGB stream** (custom streaming profile) for a steady 10+ fps.
5. **Use the 3D hand position** to time pick-up and put-down exactly.
6. **More tasks:** N items, sorting by colour, assembly sequences, timed challenges and scoring.
7. **A teacher dashboard:** session logs, mistakes per step, time per step, exported as CSV.
8. **Multi-language speech** and adjustable feedback (beginner / expert).
9. **Packaging:** a one-command installer, a systemd service, a config file instead of code constants.

---

## 11. Advanced use cases for Aria glasses

Aria Gen 2 combines egocentric RGB video, 4 SLAM cameras, eye tracking, hand tracking, head tracking (VIO), spatial audio and more in a pair of glasses, which opens many research and training applications:

- **Skills training and coaching:** assembly, maintenance, lab procedures, cooking. The system checks each step and corrects mistakes as they happen, as this project does for stacking.
- **Industrial quality assurance:** verify that parts are installed in the right order and that no step is skipped; log evidence for audits.
- **Rehabilitation and occupational therapy:** guide and measure fine-motor tasks (grasping, placing, sorting) and track progress over sessions.
- **Assistive technology:** describe surroundings, read labels, find objects, and support people with low vision or memory impairment.
- **Attention and cognition research:** where people look (gaze), how long, and how that relates to errors and learning.
- **Human-robot interaction and robot learning:** record expert demonstrations (hands, gaze, objects in 3D) to teach robots by imitation.
- **Spatial mapping and contextual AI:** build 3D maps of rooms and give context-aware help ("the screwdriver is in the second drawer").
- **Education:** hands-on science and engineering labs with step-by-step guidance and automatic feedback.
- **Sports and ergonomics:** analyse posture, head movement and hand technique; warn about unsafe lifting or movement.
- **Dataset collection:** egocentric multimodal datasets for machine-perception research.

---

## 12. Demo checklist

- [ ] Glasses charged, paired, privacy switch **off**, volume up
- [ ] Orin clock correct (`date`), environment active, `aria_gen2 device list` shows the glasses
- [ ] A `.vrs` recording in `~/aria_stacking/recordings/` (for calibration)
- [ ] **Bright, even light**; dark matte sheet; **clear desk** around it
- [ ] Three items clearly different in size (and ideally colour), placed apart on the sheet
- [ ] Wearer seated at a fixed spot, whole sheet in view
- [ ] Rehearse once: point → "Got it" → move head → "Ready" → one wrong placement → full stack
- [ ] Keep one good run saved with `--save` as a **backup video**

---

## 13. References

- Aria Gen 2 Quick Start: https://facebookresearch.github.io/projectaria_tools/gen2/ark/quick-start
- Client SDK getting started: https://facebookresearch.github.io/projectaria_tools/gen2/ark/client-sdk/start
- CLI quick reference: https://facebookresearch.github.io/projectaria_tools/gen2/ark/client-sdk/cli-reference
- SDK troubleshooting: https://facebookresearch.github.io/projectaria_tools/gen2/ark/support/sdk
- Project Aria Tools installation: https://facebookresearch.github.io/projectaria_tools/gen2/research-tools/projectariatools/installation

---

*Built with Meta Project Aria Gen 2, the Aria Client SDK, Project Aria Tools and OpenCV. Project Aria is a research device from Meta. This project is not affiliated with or endorsed by Meta.*
