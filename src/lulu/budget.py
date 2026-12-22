"""The daily budget: what is spent today, and whether the chat must rest."""

import logging
from datetime import date

from .store import LogEntry, Store

logger = logging.getLogger(__name__)


class Budget:
    # shortcut: reservations live in one process, use the store if an Instance runs several.

    def __init__(self, store: Store, daily_usd: float) -> None:
        self._store = store
        self._daily_usd = daily_usd
        self._unsaved: dict[date, float] = {}
        self._reserved = 0.0  # what the requests now running may cost

    def reserve(self, day: date, usd: float) -> bool:
        """Hold what a request may cost until it is settled, unless the budget is used up."""
        spent = self._store.spent_on(day) + self._unsaved.get(day, 0)
        if spent + self._reserved >= self._daily_usd:
            return False
        self._reserved += usd
        return True

    def settle(self, entry: LogEntry, reserved_usd: float) -> None:
        """Swap a finished request's reservation for its real cost.

        If saving fails, the cost still counts until a restart.
        """
        self._reserved -= reserved_usd
        try:
            self._store.add_request(entry)
        except Exception:
            logger.exception("could not save a request to the store")
            day = entry.time.date()
            self._unsaved = {**self._unsaved, day: self._unsaved.get(day, 0) + entry.cost_usd}
