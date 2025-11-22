
from typing import Dict, Any
import numpy as np

try:
    import mediapipe as mp
    _MP_OK = True
except Exception:
    mp = None
    _MP_OK = False

import cv2

def _norm(v):
    return float(np.linalg.norm(v) + 1e-6)

def _pt(lmk, w, h):
    return np.array([lmk.x * w, lmk.y * h], dtype=float)

def _clasificar_mano(pts):
    if pts is None or len(pts) != 21:
        return "desconocido"
    PALMA = 0
    dedos = {"indice":[5,6,7,8], "medio":[9,10,11,12], "anular":[13,14,15,16], "menique":[17,18,19,20], "pulgar":[1,2,3,4]}
    palma = pts[PALMA]
    ext = {}
    for k, ids in dedos.items():
        tip = pts[ids[-1]]; base = pts[ids[0]]
        d_tip = _norm(tip - palma); d_base = _norm(base - palma)
        ext[k] = d_tip/d_base if d_base>0 else 0.0
    if ext["indice"]>1.6 and ext["medio"]<1.2 and ext["anular"]<1.2 and ext["menique"]<1.2:
        return "indice"
    if all(v<1.2 for v in ext.values()):
        return "punio"
    if sum(v>1.5 for v in ext.values())>=3:
        return "abierta"
    return "desconocido"

class ReconGestos:
    def __init__(self, conf_mano: float = 0.5, conf_pose: float = 0.5):
        self.ok = _MP_OK
        if not self.ok:
            self.hands = None; self.pose = None; return
        self.mp_hands = mp.solutions.hands
        self.mp_pose  = mp.solutions.pose
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                                         min_detection_confidence=conf_mano, min_tracking_confidence=conf_mano)
        self.pose = self.mp_pose.Pose(static_image_mode=False, model_complexity=1,
                                      enable_segmentation=False, min_detection_confidence=conf_pose,
                                      min_tracking_confidence=conf_pose)

    def inferir(self, frame) -> Dict[str, Any]:
        h, w = frame.shape[:2]
        out = {"mano_derecha":{"tipo":"desconocido","conf":0.0,"pos":None},
               "mano_izquierda":{"tipo":"desconocido","conf":0.0,"pos":None},
               "distancia_mano_cuello":1.0, "cuello_pos":None, "ok":False}
        if not self.ok: return out
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res_pose = self.pose.process(rgb)
        hombro_i = hombro_d = None
        if res_pose.pose_landmarks:
            lmk = res_pose.pose_landmarks.landmark
            hombro_i = _pt(lmk[self.mp_pose.PoseLandmark.LEFT_SHOULDER], w, h)
            hombro_d = _pt(lmk[self.mp_pose.PoseLandmark.RIGHT_SHOULDER], w, h)
            cuello = (hombro_i + hombro_d) / 2.0
            out["cuello_pos"] = (float(cuello[0]), float(cuello[1]))
        else:
            cuello = None

        res_h = self.hands.process(rgb)
        manos_pts = []
        if res_h.multi_hand_landmarks:
            for hand_lms in res_h.multi_hand_landmarks:
                pts = np.array([_pt(p, w, h) for p in hand_lms.landmark], dtype=float)
                manos_pts.append(pts)

        if len(manos_pts)>=1:
            t0 = _clasificar_mano(manos_pts[0]); p0 = manos_pts[0][0]
            out["mano_derecha"] = {"tipo":t0, "conf":0.8 if t0!="desconocido" else 0.0, "pos":(float(p0[0]), float(p0[1]))}
        if len(manos_pts)>=2:
            t1 = _clasificar_mano(manos_pts[1]); p1 = manos_pts[1][0]
            out["mano_izquierda"] = {"tipo":t1, "conf":0.8 if t1!="desconocido" else 0.0, "pos":(float(p1[0]), float(p1[1]))}

        if out["cuello_pos"] and (hombro_i is not None and hombro_d is not None):
            ancho = _norm(hombro_d - hombro_i)
            if ancho>0:
                best = None
                for key in ("mano_derecha","mano_izquierda"):
                    pos = out[key]["pos"]
                    if pos is None: continue
                    d = _norm(np.array(pos) - np.array(out["cuello_pos"]))
                    if best is None or d<best[0]:
                        best = (d, pos)
                if best: out["distancia_mano_cuello"] = float(best[0]/ancho)

        out["ok"] = bool(res_pose.pose_landmarks or (res_h.multi_hand_landmarks is not None))
        return out
