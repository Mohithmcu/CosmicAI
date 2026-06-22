"""
NASA Open API integration. Starting with APOD (Astronomy Picture of the Day) --
the simplest NASA endpoint, good for a visual demo feature.
"""
import requests
from app.config import settings

NASA_APOD_URL = "https://api.nasa.gov/planetary/apod"


def get_apod(date: str | None = None) -> dict:
    """
    Fetch NASA's Astronomy Picture of the Day.
    date: optional YYYY-MM-DD string. Defaults to today if not provided.
    Returns a dict with success/error status and the APOD data if successful.
    """
    params = {"api_key": settings.NASA_API_KEY}
    if date:
        params["date"] = date

    try:
        resp = requests.get(NASA_APOD_URL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.Timeout:
        return {"success": False, "error": "NASA API request timed out."}
    except requests.exceptions.HTTPError as e:
        return {"success": False, "error": f"NASA API returned an error: {e}"}
    except requests.exceptions.RequestException as e:
        return {"success": False, "error": f"Failed to reach NASA API: {e}"}
    except ValueError:
        return {"success": False, "error": "NASA API returned an unexpected (non-JSON) response."}

    # media_type can be 'image' or 'video' -- handle both, since code that
    # assumes it's always an image will break on video days
    media_type = data.get("media_type", "image")

    return {
        "success": True,
        "title": data.get("title", "Untitled"),
        "date": data.get("date"),
        "explanation": data.get("explanation", ""),
        "media_type": media_type,
        "url": data.get("url"),
        "hdurl": data.get("hdurl"),
        "copyright": data.get("copyright"),
    }


def format_apod_for_chat(apod_data: dict) -> str:
    """Formats an APOD result into a short, chat-friendly text response."""
    if not apod_data.get("success"):
        return f"Couldn't fetch today's astronomy picture: {apod_data.get('error', 'unknown error')}"

    title = apod_data["title"]
    explanation = apod_data["explanation"]
    media_note = "video" if apod_data["media_type"] == "video" else "image"

    short_explanation = explanation[:300] + ("..." if len(explanation) > 300 else "")
    copyright_note = f" (c) {apod_data['copyright']}" if apod_data.get("copyright") else ""

    return f"**{title}**{copyright_note}\n\n{short_explanation}\n\n[{media_note} below]"
