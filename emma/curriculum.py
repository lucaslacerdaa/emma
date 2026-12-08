"""Carrega o currículo das 32 semanas."""
from functools import lru_cache

import yaml

from . import config


@lru_cache(maxsize=1)
def _load() -> dict[int, dict]:
    with open(config.CURRICULUM_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {int(k): v for k, v in data["semanas"].items()}


def week(n: int) -> dict:
    weeks = _load()
    return weeks.get(n) or weeks[max(weeks)]


def month_of(week_n: int) -> int:
    return (week_n - 1) // 4 + 1


def is_month_end(week_n: int) -> bool:
    return week_n % 4 == 0


def all_weeks() -> dict[int, dict]:
    return _load()
