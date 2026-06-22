"""
Client for the HF Spaces inference server (your fine-tuned Mistral + LoRA adapter,
running on CPU). Given measured ~1.95s/token, requests need a generous timeout --
the default short timeouts most HTTP clients use would fail before a real
response ever comes back.
"""
import requests
import logging

from app.config import settings

logger = logging.getLogger("cosmosiq-inference-client")

INFERENCE_TIMEOUT_SECONDS = 180


def generate(prompt, max_new_tokens=50):
    """
    Calls the HF Spaces /generate endpoint.
    Returns a dict with success/error status and the generated text if successful.
    """
    if not settings.INFERENCE_URL:
        return {"success": False, "error": "INFERENCE_URL is not configured."}

    url = settings.INFERENCE_URL.rstrip("/") + "/generate"
    payload = {"prompt": prompt, "max_new_tokens": max_new_tokens}

    try:
        resp = requests.post(url, json=payload, timeout=INFERENCE_TIMEOUT_SECONDS)
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "Inference request timed out after "
            + str(INFERENCE_TIMEOUT_SECONDS)
            + "s. The model may be under heavy load or cold-starting.",
        }
    except requests.exceptions.HTTPError as e:
        return {"success": False, "error": "Inference server returned an error: " + str(e)}
    except requests.exceptions.RequestException as e:
        return {"success": False, "error": "Failed to reach inference server: " + str(e)}
    except ValueError:
        return {"success": False, "error": "Inference server returned an unexpected response."}

    return {
        "success": True,
        "text": data.get("text", ""),
        "generation_time_seconds": data.get("generation_time_seconds"),
    }


def check_health():
    """Checks the inference server's /health endpoint."""
    if not settings.INFERENCE_URL:
        return {"healthy": False, "error": "INFERENCE_URL is not configured."}

    url = settings.INFERENCE_URL.rstrip("/") + "/health"
    try:
        resp = requests.get(url, timeout=10)
        data = resp.json()
        return {"healthy": data.get("status") == "healthy", "detail": data}
    except requests.exceptions.RequestException as e:
        return {"healthy": False, "error": str(e)}
