#!/usr/bin/env python3
"""
live_assistant.py - steps 3 + 4: run the stacking assistant live on the glasses.

Streams the RGB camera from the Aria Gen 2 glasses (USB by default), runs the
detector + task tracker on each frame, and speaks warnings and the success message
through the glasses' speaker (text-to-speech).

Needs detect_objects.py and task_tracker.py in the same folder.

Usage:
  python live_assistant.py                      # USB, first connected glasses
  python live_assistant.py --interface wifi_sta # over Wi-Fi
  python live_assistant.py --no-window          # no video window (e.g. over SSH)

Keys in the video window:  r = restart the task,  q = quit.   Ctrl+C also quits.
"""
import argparse
import queue
import threading
import time

import cv2

import aria.sdk_gen2 as sdk_gen2
import aria.stream_receiver as receiver

import detect_objects as D
import task_tracker as T

INTERFACES = {
    "usb": sdk_gen2.StreamingInterface.USB_NCM,
    "wifi_sta": sdk_gen2.StreamingInterface.WIFI_STA,
    "wifi_sap": sdk_gen2.StreamingInterface.WIFI_SAP,
}

# What the glasses say for each event (None = stay quiet)
def speech_for(kind, tracker):
    nxt = tracker.expected()
    if kind == "START":
        return "Ready. Put the carton on the notebook first."
    if kind == "WRONG BLOCK PICKED UP":
        return f"Wrong block. Place the {T.SHORT[nxt]} first." if nxt else "Wrong block."
    if kind == "WRONG BLOCK PLACED":
        return "Wrong block placed. Please take it off."
    if kind == "REMOVED":
        return f"Okay. Now the {T.SHORT[nxt]}." if nxt else None
    if kind == "OK":
        return f"Good. Now the {T.SHORT[nxt]}." if nxt else None
    if kind == "STACK COMPLETE":
        return "Well done. The stack is complete."
    if kind == "STACK WRONG ORDER":
        return "The stack is in the wrong order. Largest at the bottom, smallest on top."
    return None


class LatestFrame:
    """Keeps only the newest RGB frame, so the tracker never falls behind the live view."""
    def __init__(self):
        self.lock = threading.Lock()
        self.item = None

    def put(self, image_data, image_record):
        frame = image_data.to_numpy_array()          # RGB, 1920 x 2560
        with self.lock:
            self.item = (frame, image_record.capture_timestamp_ns)

    def take(self):
        with self.lock:
            item, self.item = self.item, None
        return item


class Speaker:
    """Sends speech to the glasses one message at a time, without blocking the video."""
    def __init__(self, device):
        self.device = device
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text):
        print(f"  >> SAY: {text}")
        while not self.q.empty():                     # only the newest message matters
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.q.put(text)

    def _run(self):
        while True:
            text = self.q.get()
            try:
                self.device.render_tts(text=text)
            except Exception as e:
                print(f"  (TTS failed: {e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interface", choices=list(INTERFACES), default="usb")
    ap.add_argument("--serial", default="")
    ap.add_argument("--profile-name", default="profile9")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--save", default="",
                    help="save the session: <name>_raw.avi (plain camera) and <name>_annotated.avi")
    args = ap.parse_args()

    # --- connect and start streaming -------------------------------------------------
    client = sdk_gen2.DeviceClient()
    client.set_client_config(sdk_gen2.DeviceClientConfig())
    device = client.connect(sdk_gen2.DeviceTarget(serial=args.serial))
    print("Connected to the glasses")

    cfg = sdk_gen2.HttpStreamingConfig()
    cfg.profile_name = args.profile_name
    cfg.streaming_interface = INTERFACES[args.interface]
    device.set_streaming_config(cfg)
    device.start_streaming()          # must come first: it creates the streaming certificates

    latest = LatestFrame()
    server_cfg = sdk_gen2.HttpServerConfig()
    server_cfg.address = "0.0.0.0"
    server_cfg.port = 6768
    rx = receiver.StreamReceiver(enable_image_decoding=True)
    rx.set_server_config(server_cfg)
    rx.register_rgb_callback(latest.put)
    rx.start_server()
    print("Streaming. Put the three objects side by side and look at them for a few seconds.")

    speaker = Speaker(device)
    tracker, gains, t0 = T.Tracker(), None, None
    raw_writer = ann_writer = None
    base = args.save[:-4] if args.save.lower().endswith((".mp4", ".avi")) else args.save
    n_events = 0
    try:
        while True:
            item = latest.take()
            if item is None:
                if not args.no_window and cv2.waitKey(10) & 0xFF == ord("q"):
                    break
                time.sleep(0.01)
                continue
            rgb, ts = item
            t0 = ts if t0 is None else t0
            t = (ts - t0) / 1e9

            frame = D.to_bgr(rgb)
            s = D.WORK_WIDTH / frame.shape[1]
            frame = cv2.resize(frame, (D.WORK_WIDTH, int(frame.shape[0] * s)))
            # Colour correction: the camera adjusts its exposure during the first seconds,
            # so keep updating the correction slowly instead of fixing it on frame one.
            g = D.wb_gains(frame)
            gains = g if gains is None else 0.9 * gains + 0.1 * g

            if args.save:
                if raw_writer is None:
                    h, w = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")   # stays readable even if the program is killed
                    raw_writer = cv2.VideoWriter(base + "_raw.avi", fourcc, 5, (w, h))
                    ann_writer = cv2.VideoWriter(base + "_annotated.avi", fourcc, 5, (w, h))
                raw_writer.write(frame)

            found, _ = D.detect(frame, gains)
            seen = tracker.update(found, t)

            # speak any new events
            for _t, kind, _text in tracker.events[n_events:]:
                msg = speech_for(kind, tracker)
                if msg:
                    speaker.say(msg)
            n_events = len(tracker.events)

            T.draw(frame, tracker, seen, t)
            if ann_writer is not None:
                ann_writer.write(frame)
            if not args.no_window:
                cv2.imshow("stacking assistant", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    tracker, gains, n_events = T.Tracker(), None, 0
                    print("\n--- restarted: set the objects side by side again ---")
    except KeyboardInterrupt:
        pass
    finally:
        print("\nStopping...")
        for wr in (raw_writer, ann_writer):
            if wr is not None:
                wr.release()            # close the videos first, before anything can hang
        if raw_writer is not None:
            print(f"Saved {base}_raw.avi and {base}_annotated.avi")
        try:
            device.stop_streaming()
        except Exception as e:
            print(f"(stop_streaming: {e})")
        time.sleep(1)
        rx.stop_server()
        cv2.destroyAllWindows()
        print("Events this session:")
        for et, kind, text in tracker.events:
            print(f"  {et:6.1f}s  {kind}: {text}")


if __name__ == "__main__":
    main()
