"""
ESP32 WiFi Vitals Simulator for NexaCare Hardware Mode.

Simulates an ESP32 streaming heart_rate, oxygen_saturation, and body_temperature
to the FastAPI server (`POST /hardware/vitals`) every 2 seconds.

Usage:
    python iot/simulate_esp32.py
    python iot/simulate_esp32.py --url http://127.0.0.1:8000/hardware/vitals --once
"""
import argparse
import json
import random
import time
import urllib.error
import urllib.request


def send_sample(url: str, device_id: str) -> dict:
    payload = {
        "heart_rate": round(random.uniform(70.0, 88.0), 1),
        "oxygen_saturation": round(random.uniform(96.0, 99.5), 1),
        "body_temperature": round(random.uniform(36.4, 37.3), 1),
        "device_id": device_id,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        return {"sent": payload, "response": body}


def main():
    parser = argparse.ArgumentParser(description="Simulate ESP32 WiFi vitals stream")
    parser.add_argument("--url", default="http://127.0.0.1:8000/hardware/vitals", help="Backend POST endpoint")
    parser.add_argument("--device-id", default="esp32-band-01", help="Device identifier")
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between readings")
    parser.add_argument("--once", action="store_true", help="Send a single reading and exit")
    args = parser.parse_args()

    print(f"Streaming simulated ESP32 vitals to {args.url} (Ctrl+C to stop)...")
    while True:
        try:
            result = send_sample(args.url, args.device_id)
            print(f"[OK] Sent: {result['sent']} -> {result['response']['status']}")
        except urllib.error.URLError as exc:
            print(f"[ERR] Failed to reach {args.url}: {exc}")

        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
