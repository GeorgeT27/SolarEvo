"""Paper cards prepared by people, chosen by symptom. Offline: reads one directory of Markdown files."""

from .cards import CardError, MethodCard, load_cards
from .hints import PaperHints
from .selector import select_cards

__all__ = ["CardError", "MethodCard", "PaperHints", "load_cards", "select_cards"]
