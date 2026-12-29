"""A tiny random number generator that gives the same numbers in Python and TypeScript.

Every incident is built from a seed. The browser and the training code must build the
exact same incident from the same seed, so we cannot use Python's own `random` module.
This is mulberry32. The TypeScript twin lives in web/src/engine/rng.ts.
"""

MASK = 0xFFFFFFFF


class Rng:
    __slots__ = ("s",)

    def __init__(self, seed: int):
        self.s = seed & MASK

    def u32(self) -> int:
        self.s = (self.s + 0x6D2B79F5) & MASK
        t = self.s
        t = ((t ^ (t >> 15)) * (t | 1)) & MASK
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & MASK)) & MASK
        return (t ^ (t >> 14)) & MASK

    def below(self, n: int) -> int:
        return self.u32() % n

    def chance(self, percent: int) -> bool:
        return self.below(100) < percent

    def between(self, lo: int, hi: int) -> int:
        """A whole number from lo to hi, both included."""
        return lo + self.below(hi - lo + 1)

    def pick(self, items):
        return items[self.below(len(items))]

    def shuffle(self, items: list) -> list:
        for i in range(len(items) - 1, 0, -1):
            j = self.below(i + 1)
            items[i], items[j] = items[j], items[i]
        return items
