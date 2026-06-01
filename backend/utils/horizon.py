def horizon_to_days(horizon: str) -> int:
    mapping = {
        "1d": 1,
        "1w": 7,
        "1m": 30,
        "3m": 90,
        "6m": 180,
        "1y": 365,
    }
    return mapping.get(horizon.lower(), 7)