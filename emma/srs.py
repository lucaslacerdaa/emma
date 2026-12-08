"""Repetição espaçada com SM-2 (SuperMemo 2)."""
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass
class Card:
    ease: float = 2.5
    interval: int = 0  # dias
    reps: int = 0
    due: date | None = None


def review(card: Card, quality: int, today: date | None = None) -> Card:
    """quality: 0 (esqueci) a 5 (perfeito). Abaixo de 3 reinicia o cartão."""
    today = today or date.today()
    q = max(0, min(5, quality))
    if q < 3:
        reps, interval = 0, 1
    else:
        reps = card.reps + 1
        interval = 1 if reps == 1 else 6 if reps == 2 else round(card.interval * card.ease)
    ease = max(1.3, card.ease + 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
    return Card(ease=ease, interval=interval, reps=reps, due=today + timedelta(days=interval))
