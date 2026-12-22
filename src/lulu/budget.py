"""The daily budget: what is spent today, and whether the chat must rest."""

import logging
from datetime import date

from .store import LogEntry, Store

logger = logging.getLogger(__name__)


class Budget:
    def __init__(self, store: Store, daily_usd: float) -> None:
        self._store = store
        self._daily_usd = daily_usd
        self._unsaved: dict[date, float] = {}

    def is_spent(self, day: date) -> bool:
        spent = self._store.spent_on(day) + self._unsaved.get(day, 0)
        return spent >= self._daily_usd

    def settle(self, entry: LogEntry) -> None:
        """Save a finished request. If that fails, its cost still counts until a restart."""
        try:
            self._store.add_request(entry)
        except Exception:
            logger.exception("could not save a request to the store")
            day = entry.time.date()
            self._unsaved = {**self._unsaved, day: self._unsaved.get(day, 0) + entry.cost_usd}
