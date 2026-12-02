from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

router = APIRouter(prefix="/hardware", tags=["hardware_iot"])

STALE_THRESHOLD_SECONDS = 15.0


class HardwareVitalsInput(BaseModel):
    heart_rate: float = Field(..., ge=20, le=300, description="Heart rate in bpm")
    oxygen_saturation: float = Field(..., ge=40, le=100, description="Oxygen saturation (SpO2) percentage")
    body_temperature: float = Field(..., ge=15, le=45, description="Body temperature in Celsius")
    device_id: str = Field("esp32-band-01", max_length=64, description="ESP32 device identifier")


# In-memory store for latest readings keyed by device_id, plus pointer to most recent device.
_device_readings: dict[str, dict] = {}
_last_device_id: Optional[str] = None


@router.post("/vitals")
async def ingest_hardware_vitals(payload: HardwareVitalsInput):
    """
    Receives live sensor readings (heart_rate, oxygen_saturation, body_temperature)
    from an ESP32 over WiFi and stores the latest snapshot in memory.
    """
    global _last_device_id

    now = datetime.now(timezone.utc)
    record = {
        "device_id": payload.device_id,
        "heart_rate": round(payload.heart_rate, 1),
        "oxygen_saturation": round(payload.oxygen_saturation, 1),
        "body_temperature": round(payload.body_temperature, 1),
        "received_at": now.isoformat(),
        "_timestamp": now,
    }
    _device_readings[payload.device_id] = record
    _last_device_id = payload.device_id

    return {
        "status": "ok",
        "message": "Vitals received from ESP32",
        "device_id": payload.device_id,
        "received_at": record["received_at"],
    }


@router.get("/vitals/latest")
async def get_latest_hardware_vitals(device_id: Optional[str] = Query(None)):
    """
    Returns the latest ESP32 readings along with connection freshness metadata
    for the Hardware Mode frontend to auto-fill sensor fields.
    """
    target_id = device_id or _last_device_id
    record = _device_readings.get(target_id) if target_id else None

    if not record:
        return {
            "connected": False,
            "status": "waiting",
            "device_id": device_id,
            "heart_rate": None,
            "oxygen_saturation": None,
            "body_temperature": None,
            "received_at": None,
            "age_seconds": None,
        }

    age_seconds = (datetime.now(timezone.utc) - record["_timestamp"]).total_seconds()
    is_live = age_seconds <= STALE_THRESHOLD_SECONDS

    return {
        "connected": is_live,
        "status": "live" if is_live else "stale",
        "device_id": record["device_id"],
        "heart_rate": record["heart_rate"],
        "oxygen_saturation": record["oxygen_saturation"],
        "body_temperature": record["body_temperature"],
        "received_at": record["received_at"],
        "age_seconds": round(age_seconds, 1),
    }


@router.delete("/vitals/latest")
async def clear_hardware_vitals(device_id: Optional[str] = Query(None)):
    """Clears cached ESP32 readings (useful when starting a new patient session)."""
    global _last_device_id

    if device_id:
        _device_readings.pop(device_id, None)
        if _last_device_id == device_id:
            _last_device_id = next(iter(_device_readings), None)
    else:
        _device_readings.clear()
        _last_device_id = None

    return {"status": "cleared"}
