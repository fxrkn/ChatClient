"""Time helpers. Timestamps are stored in UTC; "days" are local."""

from __future__ import annotations

from datetime import UTC, date, datetime, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def utcnow() -> datetime:
    return datetime.now(UTC)


def to_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="microseconds")


def from_iso(s: str) -> datetime:
    return datetime.fromisoformat(s)


def resolve_tz(name: str) -> tzinfo | None:
    """``None`` means the system's local timezone."""
    if not name or name == "auto":
        return None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as e:
        raise ValueError(f"unknown timezone {name!r}") from e


def to_local(dt: datetime, tz: tzinfo | None) -> datetime:
    return dt.astimezone(tz) if tz is not None else dt.astimezone()


def local_day(dt: datetime, tz: tzinfo | None) -> date:
    """The calendar day a moment belongs to, where the user is."""
    return to_local(dt, tz).date()
