# Aria Gen 2 Stacking Assistant – Manual

The glasses watch you stack three rectangular items inside a working area marked by a **black box drawn with a board marker**, and give feedback **on screen and through the glasses' speaker**:

- The items are ranked by **size (footprint)**, not colour: **LARGE at the bottom, MEDIUM in the middle, SMALL on top**.
- Any building order is fine (for example small on medium first, then the pair onto large), as long as every item sits on a **bigger** one.
- Wrong placements, items outside the box area, and a hand about to drop a bigger item onto a smaller one all trigger an error.
- The hand skeleton the glasses track is drawn on the video.

**Setup:** Jetson Orin NX (`orinnx`, user `yz`), glasses serial `1M0YDD6H8G0241`.
**Current test items:** silver BMVC notebook (large), black power bank (medium), teal small box (small).

---

## 1. Project folder

Everything lives in `~/aria_stacking/`:

```
~/aria_stacking/
├── README.md                 this manual
├── size_version/             ← CURRENT version (size-based, marker box)
│   ├── stack_assistant.py    the program you run (live or replay)
│   ├── stack_detect.py       finds the box area and the items
│   └── stack_tracker.py      ranks items by size, checks placements
├── colour_version/           older version (green / white / teal by colour)
│   ├── live_assistant.py
│   ├── task_tracker.py
│   └── detect_objects.py
├── tools/
│   └── vrs_to_mp4.py
├── recordings/               downloaded .vrs files
└── videos/                   saved .avi / .mp4 test videos
```

`~/aria_recordings` is a shortcut to `~/aria_stacking/recordings`, so old commands still work.
The three files in each version folder must stay **together** in that folder.
Meta's sample scripts are in `~/Downloads/projectaria_client_sdk_samples_gen2/`.

### Creating the folder (once)
Put `make_project_folder.sh` in your home folder and run:
```bash
cd ~
bash make_project_folder.sh
```
It moves the files from `~` into the folders above and creates the `~/aria_recordings` shortcut.

---

## 2. Every new terminal: activate the environment

```bash
source ~/projectaria_gen2_python_env/bin/activate
```
Your prompt then starts with `(projectaria_gen2_python_env)`.
If you skip this, you get `aria_gen2: command not found` or `No module named ...`.

To make it automatic, run once:
```bash
echo "source ~/projectaria_gen2_python_env/bin/activate" >> ~/.bashrc
```

**Clock check (important when offline):** the Orin has no clock battery. Without internet it boots in 1970 and the glasses reject it (error `980`). Check with `date`; if it is wrong:
```bash
sudo date -s "2026-11-30 10:00"
```

---

## 3. Connecting the glasses

Before anything: the glasses must be **on**, **paired with your account** in the Aria Companion App, and the **privacy switch OFF**.

### 3a. USB (recommended: fast and stable)

- Use the **USB-C to USB-C cable** into the Orin's **USB-C port**.
  The USB-C to USB-A cable does **not** work (slow 12 Mbit/s serial link only).
- Check it worked:
  ```bash
  ip -br link | grep aria          # should show: aria2_usb2  UP
  aria_gen2 device list            # should show the glasses @ 10.x.x.x
  ```
- The USB address (e.g. `10.234.149.219`) can change after replugging; check with `device list`.
- On USB, leave out `--device-ip`. If a command can't find the glasses, add the USB address: `--device-ip 10.x.x.x`

### 3b. Wi-Fi (backup: slower, can drop on big downloads)

- Glasses and Orin on the **same Wi-Fi network**.
  - Glasses IP: `192.168.1.8` (check the Companion App if it changes)
  - Orin IP: `192.168.1.11` (check with `ip -br addr show enP8p1s0`)
- Add `--device-ip 192.168.1.8` to `aria_gen2` commands.
- For the assistant, use `--interface wifi_sta`.

### 3c. First-time setup (already done; repeat only if things break)

```bash
aria_doctor                                      # fixes firewall, udev and network config (asks for sudo)
aria_gen2 auth pair                              # approve on your phone (USB)
aria_gen2 --device-ip 192.168.1.8 auth pair      # same, over Wi-Fi
```
Use `aria_gen2 auth pair`, **not** `aria auth pair` (that is the old Gen 1 tool).

---

## 4. Running the size-based assistant (current version)

### Start
1. Glasses on, connected (USB recommended), privacy switch off, clock correct.
2. Draw the working box on the desk with a black board marker. Put the **three items apart, inside the loop**.
3. Run:
   ```bash
   cd ~/aria_stacking/size_version
   python stack_assistant.py                          # over USB
   python stack_assistant.py --save ~/aria_stacking/videos/test1    # USB + save videos
   python stack_assistant.py --interface wifi_sta     # over Wi-Fi
   ```
4. Wear the glasses and look at the items (normal desk view, 45–60°) for a few seconds until you hear
   **"Ready. Stack the items with the largest at the bottom and the smallest on top."**
   The screen labels the items **LARGE / MEDIUM / SMALL** and outlines the box area in yellow.
5. Stack them.

**Do not** press stream in the mobile app; the program starts the stream itself.

### What you see and hear

| Event | Screen | Spoken |
|---|---|---|
| Items learned | Yellow area, LARGE / MEDIUM / SMALL boxes | "Ready. Stack the items with the largest at the bottom and the smallest on top." |
| Correct placement | Stack text updates | "Good." |
| Bigger item on a smaller one | Red ERROR banner (stays until fixed) | "Wrong. The medium item is bigger than the small item. Please take it off." |
| Item outside the box area | Red ERROR banner | Item is outside the working area |
| Hand holding a bigger item over a smaller one | Warning | "Stop. ..." |
| Finished correctly | Green STACK COMPLETE banner | "Well done. The stack is complete." |

The **hand skeleton** (21 points) is drawn in purple/cyan. It uses the camera calibration from the newest recording in `~/aria_stacking/recordings`, so keep at least one `.vrs` there.

### Options
| Option | Use |
|---|---|
| `--save <path/name>` | Saves `name_raw.avi` (plain camera) and `name_annotated.avi` (with drawings) |
| `--replay <file.vrs or .avi>` | Run on a recording instead of live (no glasses needed) |
| `--interface wifi_sta` | Stream over Wi-Fi instead of USB |
| `--calib-vrs <file.vrs>` | Choose which recording to read the calibration from |
| `--serial 1M0YDD6H8G0241` | Choose the glasses if more than one is connected |
| `--no-window` | No video window (e.g. over SSH) |

### Keys (click the video window first)
- **r**: restart (lay the items apart again)
- **q**: quit

### Stop (important)
- Press **q** in the video window, or **Ctrl+C once** in the terminal.
- **Wait** for `Stopping...`, `Saved ...` and the event list.
- Do **not** press Ctrl+C repeatedly or close the terminal; the next start then fails with `Address already in use`.

### Replay a saved test
```bash
cd ~/aria_stacking/size_version
python stack_assistant.py --replay ~/aria_stacking/videos/test1_raw.avi
```

---

## 5. Older colour-based version

Fixed colours: green notebook (bottom), white carton (middle), teal small box (top).
```bash
cd ~/aria_stacking/colour_version
python live_assistant.py                       # live, USB
python live_assistant.py --interface wifi_sta  # live, Wi-Fi
python task_tracker.py ~/aria_stacking/recordings/<file>.vrs    # makes _tracked.mp4
python detect_objects.py ~/aria_stacking/recordings/<file>.vrs  # makes _detected.mp4
```
In `detect_objects.py`, `CARTON_COLOUR` must be `"white"` for the white carton.
Same options, keys and stop rules as section 4 (no `--replay` / `--calib-vrs`).

---

## 6. Recording and downloading

Press record in the **Aria Companion App**. Keep recordings short (20–60 s).

```bash
# USB
aria_gen2 recording list
aria_gen2 recording download -u <UUID> -o ~/aria_stacking/recordings

# Wi-Fi
aria_gen2 --device-ip 192.168.1.8 recording list
aria_gen2 --device-ip 192.168.1.8 recording download -u <UUID> -o ~/aria_stacking/recordings
```
- `-o` takes a **folder**; the file is named automatically (e.g. `Correct-Recording-1_20261129_211903.vrs`).
- If it says `No devices found` on USB, add `--device-ip 10.x.x.x`.
- Check: `ls -lh ~/aria_stacking/recordings`

---

## 7. Viewing recordings

| Task | Command |
|---|---|
| Full viewer (video, audio, sensors) | `aria_rerun_viewer --vrs ~/aria_stacking/recordings/<file>.vrs` |
| Run the size assistant on a recording | `python ~/aria_stacking/size_version/stack_assistant.py --replay ~/aria_stacking/recordings/<file>.vrs` |
| Convert RGB camera to MP4 | `python ~/aria_stacking/tools/vrs_to_mp4.py <file>.vrs <name>.mp4` (delete the `cv2.rotate` line if it comes out sideways) |
| Open a video | `xdg-open <video file>` |

---

## 8. Other useful commands

```bash
aria_gen2 streaming stop                                    # stop a stream left running
pkill -f stack_assistant.py; pkill -f live_assistant.py     # stop everything left running
python ~/Downloads/projectaria_client_sdk_samples_gen2/device_tts.py --text "Hello"   # test the speaker
python ~/Downloads/projectaria_client_sdk_samples_gen2/device_streaming.py --interface usb   # Meta's stream test
date                                                        # check the clock (must not be 1970)
```

---

## 9. Troubleshooting

### Connection
| Problem | Fix |
|---|---|
| `aria_gen2: command not found` / `No module named ...` | Activate the environment (section 2) |
| `No devices found` | Glasses on? **C-to-C** cable? Run `aria_gen2 device list`; add `--device-ip <address>` |
| `lsusb -t` shows the glasses at **12M** with only `cdc_acm` | Wrong cable: use USB-C to USB-C |
| No `aria2_usb2` in `ip -br link` | Replug; run `aria_doctor`; check `sudo dmesg \| tail -20` (want `cdc_ncm`) |
| Error `980` / certificates rejected, even after approving on the phone | Clock is wrong (1970). Connect to internet or `sudo date -s "YYYY-MM-DD HH:MM"` |
| "Paired with a different user account" | Log in with that account, unpair from the other phone, or factory reset |
| Wi-Fi download stops (`INTERNAL_ERROR`) | Use USB |

### Streaming
| Problem | Fix |
|---|---|
| `Address already in use` (port 6768) | `pkill -f stack_assistant.py` (or `live_assistant.py`), wait 2 s, `aria_gen2 streaming stop`. If needed: `sudo ss -ltnp \| grep 6768` and `kill -9 <pid>` |
| `couldn't read cert file` | `aria_gen2 streaming stop`, then start again |
| `privacy switch set to ON` | Turn the privacy switch off |
| `Failed to connect to streaming network` (Wi-Fi) | Use `--interface wifi_sta`; same network for both |
| No sound | Turn up the glasses' volume; test with `device_tts.py`; look for `TTS failed` |
| Saved video won't open | The program was killed. Stop with **q** or a single Ctrl+C |

### Size-based detection
| Problem | Likely cause / fix |
|---|---|
| No yellow area | Box not found: keep the whole box in view and redraw faint lines darker. Without it, the whole table is used |
| No "Ready" | All three items must be apart, inside the loop and in view; wait, or press **r** |
| MEDIUM and SMALL swapped | Their footprints are close and the angle adds their sides. Look from more directly above while it learns; press **r** |
| No hand skeleton | No `.vrs` in `recordings/`, or a calibration message at startup; send that message |
| Error appears late | Normal: placements are confirmed after about 1–3 s |

If anything misbehaves, run with `--save` and send the `_raw.avi` file for tuning.

---

## 10. Project status

1. ✅ Colour-based version: works on recordings and live
2. ✅ Size-based version: marker-box working area, size ranking, any building order, on-screen + spoken errors (tested on photo and simulations)
3. ⏳ Size-based version live test with the glasses
4. ⏳ Hand skeleton and hover warning (untested live)

**Known limits**
- Ranking uses the visible footprint, not true volume; items of similar size can swap at steep angles.
- Placement alerts come 1–3 s after the item lands; the hover warning comes earlier.
- Tuned from a photo of the lab desk; new lighting may need tuning.
