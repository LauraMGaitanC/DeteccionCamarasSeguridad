
import csv, os, cv2
from typing import List, Dict, Any

GREEN = (0, 200, 0)
RED = (0, 0, 255)

def draw_boxes(frame, dets: List[Dict[str, Any]]):
    for d in dets:
        x1, y1, x2, y2 = map(int, d["bbox"])
        name = d["name"]
        conf = d["conf"]
        color = RED if name.lower() in {"knife","gun","pistol","revolver","rifle"} else GREEN
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{name} {conf:.2f}", (x1, max(0, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return frame

def blur_person_regions(frame, dets: List[Dict[str, Any]], strength:int=31):
    out = frame.copy()
    for d in dets:
        if d["name"].lower() == "person":
            x1, y1, x2, y2 = map(int, d["bbox"])
            roi = out[y1:y2, x1:x2]
            if roi.size > 0:
                k = strength if strength % 2 == 1 else strength + 1
                roi = cv2.GaussianBlur(roi, (k, k), 0)
                out[y1:y2, x1:x2] = roi
    return out

def ensure_csv(path:str, header:list):
    new = not os.path.exists(path)
    if new:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(header)

def append_event(path:str, row:list):
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(row)
