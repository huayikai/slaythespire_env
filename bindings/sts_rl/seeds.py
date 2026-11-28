"""Seeds. An env seed is the game's 64-bit seed; the game shows it as a base-35 string (SeedHelper.getString)."""
import hashlib

SEED_CHARS = "0123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"   # the game's alphabet (no 'O'), base 35


def seed_string(seed: int) -> str:
    """The seed as the game shows and accepts it (SeedHelper.getString over the unsigned 64-bit value)."""
    v = seed & ((1 << 64) - 1)
    out = ""
    while v:
        out = SEED_CHARS[v % 35] + out
        v //= 35
    return out or "0"


def seed_from_string(s: str) -> int:
    """Inverse of seed_string (SeedHelper.getLong: case-insensitive, 'O' reads as '0')."""
    v = 0
    for ch in s.upper().replace("O", "0"):
        v = v * 35 + SEED_CHARS.index(ch)
    return v & ((1 << 64) - 1)


def run_seed(base: int, i: int) -> int:
    """A well-spread 64-bit seed for run i of a seed list named by ``base`` (sha256; never chosen by result)."""
    return int.from_bytes(hashlib.sha256(f"sts-rl {base} {i}".encode()).digest()[:8], "big")
