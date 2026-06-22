"""
Tool service: deterministic physics calculations.
No LLM involved here -- these are exact formulas, not generated text, so there's
zero hallucination risk for the numbers themselves.
"""
import math
import re

# Physical constants
EARTH_MU = 3.986004418e14  # Earth's standard gravitational parameter, m^3/s^2
EARTH_RADIUS_M = 6_371_000  # mean Earth radius, meters


def orbital_period_seconds(altitude_km: float) -> float:
    """
    Kepler's third law for a circular orbit around Earth.
    altitude_km: altitude above Earth's surface, in kilometers.
    Returns the orbital period in seconds.
    """
    orbital_radius_m = EARTH_RADIUS_M + (altitude_km * 1000)
    period_s = 2 * math.pi * math.sqrt(orbital_radius_m**3 / EARTH_MU)
    return period_s


def orbital_velocity_ms(altitude_km: float) -> float:
    """Circular orbital velocity at a given altitude above Earth, in m/s."""
    orbital_radius_m = EARTH_RADIUS_M + (altitude_km * 1000)
    velocity = math.sqrt(EARTH_MU / orbital_radius_m)
    return velocity


def format_duration(seconds: float) -> str:
    """Human-readable duration from seconds."""
    minutes = seconds / 60
    hours = minutes / 60
    if hours >= 1:
        return f"{hours:.2f} hours ({minutes:.1f} minutes)"
    return f"{minutes:.1f} minutes ({seconds:.0f} seconds)"


def extract_altitude_km(query: str) -> float | None:
    """
    Best-effort extraction of an altitude value (in km) from a natural-language
    query, e.g. "orbital period of a satellite at 500km altitude" -> 500.0
    Returns None if no number is found, so the caller can ask for clarification
    rather than silently guessing.
    """
    # Look for patterns like "500km", "500 km", "500 kilometers"
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:km|kilometers?)", query, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def calculate_orbital_period(query: str) -> dict:
    """
    Main entry point for the tool service's orbital period calculation.
    Returns a dict with the result and a plain-language explanation, or an
    error message if the altitude couldn't be parsed from the query.
    """
    altitude_km = extract_altitude_km(query)
    if altitude_km is None:
        return {
            "success": False,
            "error": "Could not find an altitude in the query. Please specify "
                     "altitude in kilometers, e.g. 'orbital period at 500km'.",
        }

    period_s = orbital_period_seconds(altitude_km)
    velocity = orbital_velocity_ms(altitude_km)

    return {
        "success": True,
        "altitude_km": altitude_km,
        "orbital_period_seconds": period_s,
        "orbital_period_human": format_duration(period_s),
        "orbital_velocity_ms": round(velocity, 1),
        "orbital_velocity_kmh": round(velocity * 3.6, 1),
        "explanation": (
            f"For a circular orbit at {altitude_km:.0f} km altitude, the orbital "
            f"period is {format_duration(period_s)}, with an orbital velocity of "
            f"approximately {velocity:.0f} m/s ({velocity * 3.6:.0f} km/h). "
            f"Calculated via Kepler's third law -- this is an exact result, not "
            f"an LLM-generated estimate."
        ),
    }
