"""Per-IP rate limit over a sliding one-minute window."""

from collections.abc import Callable
from ipaddress import IPv6Address, ip_address, ip_network

WINDOW_SECONDS = 60
IPV6_VISITOR_PREFIX = 64  # one connection usually owns a whole /64, so count it as one Visitor


def visitor_key(ip: str) -> str:
    try:
        address = ip_address(ip.strip())
    except ValueError:
        return ip
    if not isinstance(address, IPv6Address):
        return str(address)
    if address.ipv4_mapped:
        return str(address.ipv4_mapped)
    return str(ip_network((address, IPV6_VISITOR_PREFIX), strict=False))


class RateLimiter:
    # shortcut: counts live in one process, use a shared store if an Instance runs several.

    def __init__(self, per_minute: int, clock: Callable[[], float]) -> None:
        self._per_minute = per_minute
        self._clock = clock
        self._accepted: dict[str, tuple[float, ...]] = {}
        self._last_sweep = clock()

    def allow(self, ip: str) -> bool:
        """Count one message from this IP, unless the IP is already at the limit."""
        now = self._clock()
        self._sweep(now)
        key = visitor_key(ip)
        recent = _recent(self._accepted.get(key, ()), now)
        if len(recent) >= self._per_minute:
            return False
        self._accepted[key] = (*recent, now)
        return True

    def _sweep(self, now: float) -> None:
        """Forget idle IPs once a minute, so memory stays bounded."""
        if now - self._last_sweep < WINDOW_SECONDS:
            return
        self._last_sweep = now
        self._accepted = {
            key: recent for key, times in self._accepted.items() if (recent := _recent(times, now))
        }


def _recent(times: tuple[float, ...], now: float) -> tuple[float, ...]:
    return tuple(time for time in times if now - time < WINDOW_SECONDS)
