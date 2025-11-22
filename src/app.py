import os
import time
from datetime import datetime

import cv2
import streamlit as st

from detector import WeaponDetector
from reglas import evaluar_reglas
from gestos import ReconGestos
from utils import draw_boxes, blur_person_regions, ensure_csv, append_event

st.set_page_config(page_title="Seguridad IA – MVP TRL5", layout="wide")
st.title("MVP TRL5 – Detección y Alertas en Video")
st.caption("Prototipo académico")

# ----------------- Sidebar: configuración general -----------------
model_path = st.sidebar.text_input(
    "Modelo YOLO (.pt)",
    value="models/yolo-weapon-detection.pt"
)
conf = st.sidebar.slider("Confianza mínima", 0.1, 0.9, 0.35, 0.05)
iou = st.sidebar.slider("NMS IoU", 0.1, 0.9, 0.45, 0.05)
personas_umbral = st.sidebar.slider(
    "Umbral de personas (aglomeración)", 1, 20, 6, 1
)
anon = st.sidebar.checkbox("Anonimizar personas (blur)", value=False)
guardar_snap = st.sidebar.checkbox("Guardar snapshot por evento", value=True)

# ----------------- Gestos (MediaPipe) -----------------
if "amenaza_count" not in st.session_state:
    st.session_state["amenaza_count"] = 0
if "rg" not in st.session_state:
    st.session_state["rg"] = ReconGestos()

activar_gestos = st.sidebar.checkbox(
    "Activar detección de gestos (MediaPipe)",
    value=True
)
umbral_dist_mano_cuello = st.sidebar.slider(
    "Umbral distancia mano–cuello (normalizada)",
    0.05, 0.5, 0.20, 0.01
)
frames_persistencia = st.sidebar.slider(
    "Frames de persistencia (gesto+mano en cuello)",
    3, 30, 12, 1
)

# ----------------- Fuente de video -----------------
fuente = st.selectbox(
    "Fuente de video",
    ["Archivo (data/video_prueba.mp4)", "Webcam (0)", "RTSP/URL"]
)

rtsp_url = ""
if fuente == "RTSP/URL":
    rtsp_url = st.text_input("RTSP/URL")

start = st.button("Iniciar")
stop_flag = st.button("Detener")

placeholder = st.empty()
log_placeholder = st.empty()

EVENTS_CSV = "data/eventos.csv"
ensure_csv(EVENTS_CSV, ["timestamp", "tipo", "severidad", "detalle", "snapshot", "clip"])


def obtener_src():
    if fuente.startswith("Archivo"):
        return "data/video_prueba.mp4"
    if fuente.startswith("Webcam"):
        return 0
    return rtsp_url


# ----------------- Ejecución principal -----------------
if start and not stop_flag:
    det = WeaponDetector(model_path, conf=conf, iou=iou)

    src = obtener_src()
    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        st.error(f"No se pudo abrir la fuente: {src}")
    else:
        st.success("Procesando… presiona 'Detener' o detén el script para finalizar.")

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            # --- Detección de objetos (YOLO) ---
            dets = det.detect(frame)

            if dets:
                nombres = {d["name"] for d in dets}
                print("[DEBUG] Clases detectadas en este frame:", nombres)


            # --- Gestos / mano al cuello ---
            info_gestos = {
                "mano_derecha": {"tipo": "desconocido", "pos": None},
                "mano_izquierda": {"tipo": "desconocido", "pos": None},
                "distancia_mano_cuello": 1.0,
            }
            if activar_gestos and st.session_state["rg"].ok:
                info_gestos = st.session_state["rg"].inferir(frame)

            # --- Reglas base (arma / aglomeración) ---
            eventos = evaluar_reglas(dets, personas_umbral=personas_umbral)

            # --- Regla de atraco probable: gesto + mano al cuello + persistencia ---
            amenaza = (
                info_gestos.get("mano_derecha", {}).get("tipo") in {"punio", "indice"}
                or info_gestos.get("mano_izquierda", {}).get("tipo") in {"punio", "indice"}
            )
            mano_en_cuello = info_gestos.get("distancia_mano_cuello", 1.0) < umbral_dist_mano_cuello

            if activar_gestos and (amenaza and mano_en_cuello):
                st.session_state["amenaza_count"] += 1
            else:
                st.session_state["amenaza_count"] = max(
                    0, st.session_state["amenaza_count"] - 1
                )

            if activar_gestos and st.session_state["amenaza_count"] >= frames_persistencia:
                eventos.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "tipo": "atraco_probable",
                        "severidad": "alta",
                        "detalle": "Gesto amenazante con mano cerca del cuello (persistente)",
                    }
                )
                st.session_state["amenaza_count"] = 0

            # --- Visualización ---
            vis = draw_boxes(frame.copy(), dets)
            if anon:
                vis = blur_person_regions(vis, dets)

            placeholder.image(
                cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                channels="RGB"
            )

            # --- Registro de eventos ---
            for e in eventos:
                ts = e.get("timestamp", datetime.utcnow().isoformat())
                snap_path = ""

                if guardar_snap:
                    os.makedirs("data/snaps", exist_ok=True)
                    snap_path = f"data/snaps/{e['tipo']}_{ts.replace(':','-')}.jpg"
                    cv2.imwrite(snap_path, vis)

                append_event(
                    EVENTS_CSV,
                    [
                        ts,
                        e["tipo"],
                        e["severidad"],
                        e["detalle"],
                        snap_path,
                        "",
                    ],
                )

                log_placeholder.write(
                    f"Evento: {e['tipo']} – {e['detalle']} – {ts}"
                )

          
            time.sleep(0.01)

        cap.release()
        st.info("Ejecución finalizada.")
else:
    st.info("Configura los parámetros y presiona **Iniciar**.")
