# Aria Gen 2 stacking demo (Orin)

## 1. Activate the environment

```bash
source ~/projectaria_gen2_python_env/bin/activate
```

## 2. Go to the code

```bash
cd ~/aria_stacking/size_version

sudo date -s "2026-12-04 16:30:00"
```

## 3. Run the demo

```bash
python -u stack_assistant.py
```

Run and save the video and log:

```bash
python -u stack_assistant.py --save ~/aria_stacking/videos/tape3 2>&1 | tee ~/aria_stacking/videos/tape3_log.txt

```

Replay a saved video (no glasses needed):

```bash
python -u stack_assistant.py --replay ~/aria_stacking/videos/tape3_raw.avi --no-gaze
```

## Keys

- `q` – quit
- `r` – restart
- `s` – swap two items if their size order is wrong
