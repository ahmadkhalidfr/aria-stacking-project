# Aria Gen 2 stacking demo (Orin)

## 1. Activate the environment

```bash
source ~/projectaria_gen2_python_env/bin/activate
```

## 2. Go to the code

```bash
cd ~/aria_stacking/size_version
```

## 3. Run the demo

```bash
python -u stack_assistant.py
```

Run and save the video and log:

```bash
python -u stack_assistant.py --save ~/aria_stacking/videos/demo 2>&1 | tee ~/aria_stacking/videos/demo_log.txt
```

The working area is a blue tape frame on the table (default). Its OUTER size in cm
(default: 58.4 35.6 = 23 x 14 in); give it if the frame is different, or `0 0` if unknown:

```bash
python -u stack_assistant.py --sheet-cm 58.4 35.6
```

Black tape frame instead of blue:

```bash
python -u stack_assistant.py --tape black --sheet-cm 68.6 35.6
```

Using the black sheet instead (23 x 16 in):

```bash
python -u stack_assistant.py --area sheet
```

Replay a saved video (no glasses needed):

```bash
python -u stack_assistant.py --replay ~/aria_stacking/videos/final11_raw.avi --no-gaze
```

Streaming uses Wi-Fi by default (glasses and Orin on the same network). For USB instead:

```bash
python -u stack_assistant.py --interface usb
```

## Keys

- `q` – quit
- `r` – restart
- `s` – swap two items if their size order is wrong
