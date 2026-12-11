"""Shared display formatting for maps and results."""


def money(x: float) -> str:
    if abs(x) >= 1e9:
        result = f"${x / 1e9:,.2f}bn"
        return result
    result = f"${x / 1e6:,.2f}m" if abs(x) < 1e7 else f"${x / 1e6:,.1f}m"
    return result
