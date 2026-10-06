"""The emulator side of the Pokémon Gold (Korean) demo: one PyBoy wrapper, no game logic.

The ROM is never part of this repository. Point POKEMON_ROM at your own dump of
"포켓몬스터 금" (Korean Pokémon Gold, header title POKEMON_GLDAAUK); the expected SHA-1 is
checked so every recorded run names the exact cartridge it ran on.

Stepping has one primitive, `Emu.step`, which renders every frame. An earlier probe grabbed
the screen with an extra render tick, which advanced the game by one frame per screenshot and
made two runs of the same input script diverge; with one primitive a script is reproducible.
"""

from __future__ import annotations

import time

import hashlib
import io
import os
from pathlib import Path

ROM_SHA1 = "c0ff3999e1093e1af59ef3eea3f1bfd7c1f18a65"
ROM_TITLE = "POKEMON_GLDAAUK"
BUTTONS = ("a", "b", "start", "select", "up", "down", "left", "right")


def rom_path() -> Path:
    path = os.environ.get("POKEMON_ROM")
    if not path:
        raise SystemExit("set POKEMON_ROM to your Korean Pokémon Gold ROM (.gbc)")
    return Path(path)


def check_rom(path: Path) -> str:
    data = path.read_bytes()
    sha1 = hashlib.sha1(data).hexdigest()
    title = data[0x134:0x143].decode("ascii", "replace")
    if sha1 != ROM_SHA1:
        raise SystemExit(f"{path.name}: SHA-1 {sha1} is not the Korean Gold ROM {ROM_SHA1} "
                         f"(title {title!r})")
    return sha1


class Emu:
    """Deterministic PyBoy session: same start state + same inputs -> same frames."""

    def __init__(self, path: Path | None = None, speed: int = 0):
        from pyboy import PyBoy

        self.path = path or rom_path()
        self.sha1 = check_rom(self.path)
        self.pb = PyBoy(str(self.path), window="null", cgb=True, sound_emulated=False)
        self.pb.set_emulation_speed(speed)  # 0 = unthrottled
        self.frames = 0
        self.keys: list[str] = []  # every button pressed, in order (the decision log shows them)

    # ------------------------------------------------------------------ time and input
    deadline: float | None = None  # a wall-clock limit set by the run loop for one tick

    record_dir: Path | None = None  # a frame saved every `record_every` frames, for the video
    record_every: int = 60

    def step(self, frames: int = 1) -> None:
        for _ in range(frames):
            self.pb.tick(1, True)
            self.frames += 1
            if self.record_dir is not None and self.frames % self.record_every == 0:
                self.pb.screen.image.save(self.record_dir / f"{self.frames:09d}.png")
        if self.deadline is not None and time.monotonic() > self.deadline:
            self.deadline = None
            raise TimeoutError("one tick ran over its time limit")

    def press(self, button: str, hold: int = 8, after: int = 22) -> None:
        """Hold one button for `hold` frames, release, then let `after` frames pass."""
        if button not in BUTTONS:
            raise ValueError(button)
        self.keys.append(button)
        self.pb.button_press(button)
        self.step(hold)
        self.pb.button_release(button)
        self.step(after)

    # ------------------------------------------------------------------ state
    def save(self) -> bytes:
        buffer = io.BytesIO()
        self.pb.save_state(buffer)
        return buffer.getvalue()

    def load(self, blob: bytes) -> None:
        self.pb.load_state(io.BytesIO(blob))

    def save_file(self, path: Path) -> None:
        path.write_bytes(self.save())

    def load_file(self, path: Path) -> None:
        self.load(path.read_bytes())

    # ------------------------------------------------------------------ observation
    def screen(self):
        """The current frame as an RGB numpy array (144 x 160 x 3), copied."""
        return self.pb.screen.ndarray[:, :, :3].copy()

    def image(self):
        from PIL import Image

        return Image.fromarray(self.screen())

    def screen_sig(self) -> str:
        return hashlib.blake2b(self.pb.screen.ndarray[:, :, :3].tobytes(),
                               digest_size=8).hexdigest()

    def byte(self, address: int, bank: int | None = None) -> int:
        return self.pb.memory[bank, address] if bank is not None else self.pb.memory[address]

    def bytes(self, address: int, length: int, bank: int | None = None) -> list[int]:
        return [self.byte(address + i, bank) for i in range(length)]

    def wram(self) -> bytes:
        """All of work RAM: bank 0 (C000-CFFF) and banks 1-7 (D000-DFFF), 32 KiB."""
        out = bytearray(self.pb.memory[0xC000:0xD000])
        for bank in range(1, 8):
            # PyBoy 2 rejects a banked slice that ends at 0xE000 ("VRAM bank" bounds check),
            # while single reads up to 0xDFFF work, so read the last byte on its own.
            out += bytes(self.pb.memory[bank, 0xD000:0xDFFF])
            out.append(self.pb.memory[bank, 0xDFFF])
        return bytes(out)

    def close(self) -> None:
        self.pb.stop(save=False)


def wram_address(offset: int) -> tuple[int, int | None]:
    """Offset into `Emu.wram()` -> (address, bank)."""
    if offset < 0x1000:
        return 0xC000 + offset, None
    bank, inner = divmod(offset - 0x1000, 0x1000)
    return 0xD000 + inner, bank + 1
