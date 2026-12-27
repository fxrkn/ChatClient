"""What the home screen says. To add a greeting, add a line."""

from __future__ import annotations

import random

GREETINGS: tuple[str, ...] = (
    "ChatClient",
    "Hello!",
    "Hi there!",
    "Welcome back!",
    "Good to see you!",
    "Merhaba!",
    "Hola!",
    "Bonjour!",
    "Ciao!",
    "Hallo!",
    "Olá!",
    "Yaho!",
    "Konnichiwa!",
)


def choose(last: str | None = None) -> str:
    """One at random, but never the ``last`` one again."""
    return random.choice([g for g in GREETINGS if g != last])
