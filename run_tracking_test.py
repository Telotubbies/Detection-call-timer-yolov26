"""
run_tracking_test.py
Run phone-call tracking on all 3 CCTV videos using the trained YOLO model.
Outputs: annotated output video (.mp4) + JSON results per video

Usage:
    python run_tracking_test.py
"""

import json
import math
import cv2
from pathlib import Path
from datetime import datetime

from ultralytics import YOLO

# ── Config ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent

BEST_WEIGHTS = PROJECT_ROOT / "runs/detect/runs/train/yolo26x_phase2/weights/best.pt"
if not BEST_WEIGHTS.exists():
    BEST_WEIGHTS = PROJECT_ROOT / "runs/detect/runs/train/yolo26x_phase1/weights/best.pt"

VIDEOS = [
    PROJECT_ROOT / "7d76e90a-e664-4333-8e02-e8a0894b75ef.mp4",
    PROJECT_ROOT / "6bd17859-3634-4caa-b1ab-2a27b02cd0f0.mp4",
    PROJECT_ROOT / "6bd17859-3634-4caa-b1ab-2a27b02cd0f0 (1).mp4",
]

OUTPUT_DIR           = PROJECT_ROOT / "output_videos"
FPS                  = 25.0
CONF                 = 0.15   # global fallback
IOU                  = 0.5
IMGSZ                = 640
HALF                 = True    # fp16 → cuts VRAM ~50%
DEVICE               = 0       # GPU 0
TRACKER              = "botsort.yaml"
SHOW_REALTIME        = True    # realtime window (requires opencv-python with GUI)
PHONE_DIST_THRESHOLD = 0.5

# ── Per-class confidence thresholds ─────────────────────────────────────────
CONF_HEAD   = 0.10   # lower → catch small/distant heads
CONF_PERSON = 0.20
CONF_PHONE  = 0.20

# ── Head box size limits (fraction of frame W or H) ─────────────────────────
# Real overhead head ≈ 3–18% of frame width
HEAD_MIN_FRAC = 0.02   # smaller → noise / artifact
HEAD_MAX_FRAC = 0.25   # larger  → false positive (table, floor patch, etc.)
# Aspect ratio limit: head should be roughly square (w/h between 0.4 and 2.5)
HEAD_MAX_ASPECT = 2.5

CLS_HEAD, CLS_PERSON, CLS_PHONE = 0, 1, 2

# BGR colors for OpenCV
COLOR_PERSON_NORMAL  = (0, 255, 0)      # green
COLOR_PERSON_CALLING = (0, 0, 255)      # red
COLOR_HEAD           = (255, 0, 255)    # magenta
COLOR_PHONE          = (0, 255, 255)    # yellow
COLOR_TEXT_BG        = (0, 0, 0)        # black bg for text

# ── Helper functions ─────────────────────────────────────────────────────────
def box_center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

def box_diagonal(box):
    return math.sqrt((box[2] - box[0]) ** 2 + (box[3] - box[1]) ** 2)

def point_in_box(pt, box):
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]

def center_dist(b1, b2):
    c1, c2 = box_center(b1), box_center(b2)
    return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)

def is_valid_head(box, frame_w, frame_h):
    """Return True if head box is plausibly sized for CCTV overhead view."""
    bw = box[2] - box[0]
    bh = box[3] - box[1]
    if bw <= 0 or bh <= 0:
        return False
    frac_w = bw / frame_w
    frac_h = bh / frame_h
    frac   = max(frac_w, frac_h)
    aspect = bw / bh
    if frac < HEAD_MIN_FRAC or frac > HEAD_MAX_FRAC:
        return False
    if aspect > HEAD_MAX_ASPECT or aspect < (1.0 / HEAD_MAX_ASPECT):
        return False
    return True

def detect_phone_calls(detections, dist_threshold=PHONE_DIST_THRESHOLD,
                       frame_w=640, frame_h=360):
    persons = [d for d in detections
               if d["cls"] == CLS_PERSON and d["conf"] >= CONF_PERSON]
    heads   = [d for d in detections
               if d["cls"] == CLS_HEAD
               and d["conf"] >= CONF_HEAD
               and is_valid_head(d["box"], frame_w, frame_h)]
    phones  = [d for d in detections
               if d["cls"] == CLS_PHONE and d["conf"] >= CONF_PHONE]

    results = []
    for person in persons:
        pb = person["box"]
        matched_heads = [h for h in heads if point_in_box(box_center(h["box"]), pb)]
        if not matched_heads:
            results.append({"person": person, "head": None,
                            "phone": None, "phone_call": False, "norm_dist": None})
            continue
        head   = max(matched_heads, key=lambda h: h["conf"])
        hb     = head["box"]
        h_diag = max(box_diagonal(hb), 1.0)
        best_phone, min_nd = None, float("inf")
        for phone in phones:
            nd = center_dist(hb, phone["box"]) / h_diag
            if nd < min_nd:
                min_nd, best_phone = nd, phone
        phone_call = best_phone is not None and min_nd < dist_threshold
        results.append({
            "person"    : person,
            "head"      : head,
            "phone"     : best_phone if phone_call else None,
            "phone_call": phone_call,
            "norm_dist" : min_nd,
        })
    return results

def draw_label(frame, text, x1, y1, color):
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness  = 1
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    y1 = max(y1, th + 4)
    cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw + 2, y1), COLOR_TEXT_BG, -1)
    cv2.putText(frame, text, (x1 + 1, y1 - 2), font, font_scale, color, thickness)

def draw_box(frame, box, color, label=None, thickness=2):
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        draw_label(frame, label, x1, y1, color)

# ── Main tracking loop ───────────────────────────────────────────────────────
def process_video(model, video_path: Path, fps: float = FPS):
    print(f"\n{'='*60}")
    print(f"Video : {video_path.name}")
    print(f"{'='*60}")

    cap = cv2.VideoCapture(str(video_path))
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    real_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    cap.release()

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"output_{video_path.stem}.mp4"
    writer   = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        real_fps,
        (W, H),
    )

    phone_events = []
    phone_state  = {}
    frame_idx    = 0

    for result in model.track(
        str(video_path),
        tracker=TRACKER,
        stream=True,
        conf=CONF,
        iou=IOU,
        imgsz=IMGSZ,
        half=HALF,
        device=DEVICE,
        persist=True,
        verbose=False,
    ):
        frame = result.orig_img.copy()
        fH, fW = frame.shape[:2]

        if result.boxes.id is None:
            # draw frame counter, write blank frame
            cv2.putText(frame, f"Frame {frame_idx}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            writer.write(frame)
            frame_idx += 1
            continue

        dets = []
        for bx, cls, conf, tid in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.cls.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.id.tolist(),
        ):
            dets.append({"cls": int(cls), "box": tuple(bx),
                         "conf": float(conf), "track_id": int(tid)})

        call_results = detect_phone_calls(dets, frame_w=fW, frame_h=fH)

        # ── draw non-person detections first (heads, phones) ──────────────
        matched_heads  = set()
        matched_phones = set()
        for r in call_results:
            if r["head"]:
                matched_heads.add(id(r["head"]))
            if r["phone"]:
                matched_phones.add(id(r["phone"]))

        for d in dets:
            if d["cls"] == CLS_HEAD:
                draw_box(frame, d["box"], COLOR_HEAD,
                         f"Head {d['track_id']} {d['conf']:.2f}")
            elif d["cls"] == CLS_PHONE:
                draw_box(frame, d["box"], COLOR_PHONE,
                         f"Phone {d['track_id']} {d['conf']:.2f}")

        # ── draw person detections with call status ────────────────────────
        for r in call_results:
            tid = r["person"].get("track_id")
            calling = r["phone_call"]
            color   = COLOR_PERSON_CALLING if calling else COLOR_PERSON_NORMAL
            label   = (f"CALLING id={tid}" if calling
                       else f"Person id={tid} {r['person']['conf']:.2f}")
            draw_box(frame, r["person"]["box"], color, label, thickness=3 if calling else 2)

            # phone call events tracking
            if tid is not None:
                if calling and tid not in phone_state:
                    phone_state[tid] = frame_idx
                elif not calling and tid in phone_state:
                    start = phone_state.pop(tid)
                    phone_events.append({
                        "person_id"          : tid,
                        "phone_call_start"   : round(start / real_fps, 2),
                        "phone_call_end"     : round(frame_idx / real_fps, 2),
                        "phone_call_duration": round((frame_idx - start) / real_fps, 2),
                        "start_frame"        : start,
                        "end_frame"          : frame_idx,
                    })

        # ── HUD overlay ───────────────────────────────────────────────────
        n_calling = sum(r["phone_call"] for r in call_results)
        ts        = frame_idx / real_fps
        hud = (f"Frame {frame_idx} | {ts:.1f}s | "
               f"Persons:{len(call_results)} | CALLING:{n_calling}")
        cv2.rectangle(frame, (0, 0), (len(hud) * 9 + 10, 28), (0, 0, 0), -1)
        cv2.putText(frame, hud, (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        writer.write(frame)

        if SHOW_REALTIME:
            cv2.imshow(f"Tracking: {video_path.name}  |  [Q] quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("  Stopped by user (Q)")
                break

        frame_idx += 1

        if frame_idx % 500 == 0:
            print(f"  {frame_idx} frames | active callers: {len(phone_state)}")

    # close open events
    for tid, start in phone_state.items():
        phone_events.append({
            "person_id"          : tid,
            "phone_call_start"   : round(start / real_fps, 2),
            "phone_call_end"     : round(frame_idx / real_fps, 2),
            "phone_call_duration": round((frame_idx - start) / real_fps, 2),
            "start_frame"        : start,
            "end_frame"          : frame_idx,
        })

    writer.release()
    if SHOW_REALTIME:
        cv2.destroyAllWindows()
    print(f"\n  Output video : {out_path}")
    print(f"  {frame_idx} frames ({frame_idx/real_fps:.1f}s) | {len(phone_events)} phone call event(s)")
    for ev in phone_events:
        print(f"    Person {ev['person_id']:3d}: "
              f"{ev['phone_call_start']}s – {ev['phone_call_end']}s  "
              f"({ev['phone_call_duration']}s)")

    return {
        "video"        : video_path.name,
        "output_video" : str(out_path),
        "fps"          : real_fps,
        "total_frames" : frame_idx,
        "duration_sec" : round(frame_idx / real_fps, 2),
        "total_events" : len(phone_events),
        "events"       : phone_events,
    }

# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not BEST_WEIGHTS.exists():
        print(f"ERROR: Model weights not found at {BEST_WEIGHTS}")
        exit(1)

    print(f"Loading model : {BEST_WEIGHTS}")
    print(f"Output folder : {OUTPUT_DIR}")
    model = YOLO(str(BEST_WEIGHTS))

    all_results = []
    for video in VIDEOS:
        if not video.exists():
            print(f"SKIP: {video.name} not found")
            continue
        all_results.append(process_video(model, video))

    output = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "model"       : str(BEST_WEIGHTS),
        "conf"        : CONF,
        "tracker"     : TRACKER,
        "videos"      : all_results,
    }
    out_json = PROJECT_ROOT / "tracking_results.json"
    with open(out_json, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Done. JSON saved to : {out_json}")
    print(f"Total phone call events : {sum(r['total_events'] for r in all_results)}")
