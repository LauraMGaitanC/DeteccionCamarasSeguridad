
from typing import List, Dict, Any
from datetime import datetime
import uuid

WEAPON_LIKE = {"knife", "gun", "pistol", "revolver", "rifle"}
PERSON_LIKE = {"person"}

def evaluar_reglas(dets: List[Dict[str, Any]], personas_umbral:int=5) -> List[Dict[str, Any]]:
    eventos = []
    ts = datetime.utcnow().isoformat()

    # Regla arma
    hay_arma = any(d["name"].lower() in WEAPON_LIKE for d in dets)
    if hay_arma:
        eventos.append({"id": str(uuid.uuid4()), "tipo":"arma", "severidad":"alta", "timestamp":ts, "detalle":"Detección de objeto tipo arma"})

    # Regla aglomeración
    personas = sum(1 for d in dets if d["name"].lower() in PERSON_LIKE)
    if personas >= personas_umbral:
        eventos.append({"id": str(uuid.uuid4()), "tipo":"aglomeracion", "severidad":"media", "timestamp":ts, "detalle":f"{personas} personas en escena"})

    return eventos
