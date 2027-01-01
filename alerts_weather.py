import json
import os
import urllib.request
import urllib.parse
from datetime import datetime, timezone

ALERTS_FILE = "alerts_history.json"


def fetch_open_meteo_features(lat: float = 31.4504, lon: float = 73.1350) -> dict:
    """Fetches daily weather from Open-Meteo (no API key) and computes 7d/14d averages."""
    url = (
        "https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        "&daily=temperature_2m_max,temperature_2m_min,temperature_2m_mean,"
        "relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max"
        "&past_days=14&forecast_days=1&timezone=auto"
    )
    with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    daily = data["daily"]
    t_mean = [x for x in daily["temperature_2m_mean"] if x is not None]
    t_max = [x for x in daily["temperature_2m_max"] if x is not None]
    t_min = [x for x in daily["temperature_2m_min"] if x is not None]
    hum = [x for x in daily["relative_humidity_2m_mean"] if x is not None]
    rain = [x for x in daily["precipitation_sum"] if x is not None]
    wind = [x for x in daily["wind_speed_10m_max"] if x is not None]

    def avg(vals, n):
        chunk = vals[-n:] if len(vals) >= n else vals
        return round(sum(chunk) / max(len(chunk), 1), 2)

    def total(vals, n):
        chunk = vals[-n:] if len(vals) >= n else vals
        return round(sum(chunk), 2)

    return {
        "mean_temp_7d": avg(t_mean, 7),
        "max_temp_7d": avg(t_max, 7),
        "min_temp_7d": avg(t_min, 7),
        "humidity_7d": avg(hum, 7),
        "rainfall_7d": total(rain, 7),
        "wind_7d": avg(wind, 7),
        "mean_temp_14d": avg(t_mean, 14),
        "humidity_14d": avg(hum, 14),
        "rainfall_14d": total(rain, 14),
    }


def load_alerts() -> list:
    if not os.path.exists(ALERTS_FILE):
        return []
    try:
        with open(ALERTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_alert(crop: str, pest: str, prob: float, threshold: float = 0.70) -> dict:
    alerts = load_alerts()
    entry = {
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "crop": crop,
        "pest": pest,
        "probability": round(float(prob), 4),
        "high_risk": bool(prob >= threshold),
    }
    alerts.insert(0, entry)
    alerts = alerts[:100]
    with open(ALERTS_FILE, "w", encoding="utf-8") as f:
        json.dump(alerts, f, indent=2)

    if entry["high_risk"]:
        send_telegram_alert(
            f"AgriShield High-Risk Alert: {crop} / {pest} -> {prob*100:.1f}% ({entry['time']})"
        )
    return entry


def send_telegram_alert(message: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    query = urllib.parse.urlencode({"chat_id": chat_id, "text": message})
    url = f"https://api.telegram.org/bot{token}/sendMessage?{query}"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.status == 200
    except Exception:
        return False
