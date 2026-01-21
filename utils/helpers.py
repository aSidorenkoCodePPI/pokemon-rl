"""
Helper utilities for Pokemon Blue RL
"""

import os
import hashlib
from pathlib import Path
from typing import Optional


def verify_rom(rom_path: str, expected_sha1: str = None) -> bool:
    """
    Verify ROM file exists and optionally check hash.

    Args:
        rom_path: Path to ROM file
        expected_sha1: Expected SHA1 hash (optional)

    Returns:
        True if ROM is valid
    """
    path = Path(rom_path)

    if not path.exists():
        print(f"ROM not found: {rom_path}")
        return False

    # Check file size (Pokemon Blue should be ~1MB)
    size = path.stat().st_size
    if size < 500000 or size > 2000000:
        print(f"ROM file size unexpected: {size} bytes")
        return False

    # Optionally verify hash
    if expected_sha1:
        sha1 = hashlib.sha1()
        with open(path, "rb") as f:
            sha1.update(f.read())

        actual_hash = sha1.hexdigest()
        if actual_hash != expected_sha1:
            print(f"ROM hash mismatch:")
            print(f"  Expected: {expected_sha1}")
            print(f"  Actual:   {actual_hash}")
            return False

    return True


def create_initial_state(
    rom_path: str, state_path: str, skip_intro: bool = True
) -> bool:
    """
    Create initial save state by playing through intro.

    This function opens the game and lets you manually play
    until you have your starter Pokemon, then saves the state.

    Args:
        rom_path: Path to ROM file
        state_path: Path to save state file
        skip_intro: If True, attempts to skip intro automatically

    Returns:
        True if state was created successfully
    """
    from pyboy import PyBoy

    print("Creating initial save state...")
    print("Play the game until you have your starter Pokemon,")
    print("then press 'S' to save state and 'Q' to quit.")

    pyboy = PyBoy(rom_path, window="SDL2")
    pyboy.set_emulation_speed(1)

    try:
        while True:
            pyboy.tick()

            # Check for key presses (this is a simplified version)
            # In practice, you'd use proper event handling

    except KeyboardInterrupt:
        pass

    # Save state
    with open(state_path, "wb") as f:
        pyboy.save_state(f)

    pyboy.stop()

    print(f"State saved to {state_path}")
    return True


def get_device() -> str:
    """
    Get the best available device for training.

    Returns:
        Device string ('cuda', 'mps', or 'cpu')
    """
    import torch

    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def format_number(n: int) -> str:
    """Format large numbers with commas."""
    return f"{n:,}"


def format_time(seconds: float) -> str:
    """Format seconds into human-readable time."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


# Pokemon Blue specific memory addresses for reference
POKEMON_BLUE_SHA1 = "d7037c83e1ae5b39bde3c30787637ba1d4c48ce2"

# Map names for logging
MAP_NAMES = {
    0x00: "Pallet Town",
    0x01: "Viridian City",
    0x02: "Pewter City",
    0x03: "Cerulean City",
    0x04: "Lavender Town",
    0x05: "Vermilion City",
    0x06: "Celadon City",
    0x07: "Fuchsia City",
    0x08: "Cinnabar Island",
    0x09: "Indigo Plateau",
    0x0A: "Saffron City",
    0x0C: "Route 1",
    0x0D: "Route 2",
    0x0E: "Route 3",
    0x0F: "Route 4",
    0x21: "Route 22",
    0x33: "Viridian Forest",
    0x36: "Pewter Gym",
    0x28: "Oak's Lab",
    0x25: "Player House 1F",
    0x26: "Player House 2F",
}


def get_map_name(map_id: int) -> str:
    """Get human-readable map name."""
    return MAP_NAMES.get(map_id, f"Unknown ({hex(map_id)})")
