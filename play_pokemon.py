"""
Manual Play Script for Pokemon Blue

Play Pokemon Blue manually with PyBoy to create save states for RL training.
Simple script - no dependencies other than PyBoy.

Usage:
    python play_pokemon.py                                    # Start from ROM
    python play_pokemon.py --rom PokemonBlue.gb               # Specify ROM
    python play_pokemon.py --load states/has_starter.state    # Load existing state

Controls (PyBoy SDL2 default mappings):
    Arrow Keys: D-Pad (Move)
    A: A button
    S: B button
    Enter: Start
    Backspace: Select
    Space: Turbo (hold for fast forward)

Save State:
    Press 'S' in the terminal to save state
    Or close window and confirm save

The script will print game info periodically (location, party, etc.)
"""

import argparse
import sys
import threading
from pathlib import Path
from datetime import datetime


def get_map_name(map_id: int) -> str:
    """Get human-readable map name from ID."""
    map_names = {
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
        0x10: "Route 5",
        0x11: "Route 6",
        0x12: "Route 7",
        0x13: "Route 8",
        0x14: "Route 9",
        0x15: "Route 10",
        0x21: "Route 22",
        0x25: "Player House 1F",
        0x26: "Player House 2F",
        0x27: "Rival's House",
        0x28: "Oak's Lab",
        0x29: "Viridian Pokemon Center",
        0x2A: "Viridian Mart",
        0x33: "Viridian Forest",
        0x34: "Pewter Museum 1F",
        0x35: "Pewter Museum 2F",
        0x36: "Pewter Gym",
        0x3A: "Pewter Pokemon Center",
        0x3B: "Mt. Moon 1F",
        0x3C: "Mt. Moon B1F",
        0x3D: "Mt. Moon B2F",
    }
    return map_names.get(map_id, f"Unknown ({hex(map_id)})")


def get_pokemon_name(species_id: int) -> str:
    """Get Pokemon name from species ID (Gen 1 internal IDs)."""
    # Gen 1 uses internal IDs, not Pokedex numbers
    pokemon_names = {
        0x00: "(None)",
        0x99: "Bulbasaur",
        0x09: "Ivysaur",
        0x9A: "Venusaur",
        0xB0: "Charmander",
        0xB2: "Charmeleon",
        0xB4: "Charizard",
        0xB1: "Squirtle",
        0xB3: "Wartortle",
        0x1C: "Blastoise",
        0x7B: "Caterpie",
        0x7C: "Metapod",
        0x7D: "Butterfree",
        0x70: "Weedle",
        0x71: "Kakuna",
        0x72: "Beedrill",
        0x24: "Pidgey",
        0x96: "Pidgeotto",
        0x97: "Pidgeot",
        0xA5: "Rattata",
        0xA6: "Raticate",
        0x05: "Spearow",
        0x23: "Fearow",
        0x6C: "Ekans",
        0x2D: "Arbok",
        0x54: "Pikachu",
        0x55: "Raichu",
        0x60: "Sandshrew",
        0x61: "Sandslash",
        0x0F: "Nidoran F",
        0xA8: "Nidorina",
        0x10: "Nidoqueen",
        0x03: "Nidoran M",
        0xA7: "Nidorino",
        0x07: "Nidoking",
    }
    return pokemon_names.get(species_id, f"Pokemon #{species_id}")


def input_listener(save_flag: dict, quit_flag: dict):
    """Background thread to listen for keyboard input in terminal."""
    while not quit_flag.get("quit", False):
        try:
            cmd = input()
            if cmd.lower() in ("s", "save"):
                save_flag["save"] = True
                print("\n>>> Save requested! Saving state...\n")
            elif cmd.lower() in ("q", "quit"):
                quit_flag["quit"] = True
                print("\n>>> Quit requested!\n")
        except EOFError:
            break
        except Exception:
            break


def play_pokemon(rom_path: str, load_state: str = None, output_state: str = None):
    """
    Play Pokemon Blue with PyBoy.

    Args:
        rom_path: Path to ROM file
        load_state: Path to state file to load (optional)
        output_state: Path to save state file (default: auto-generated)
    """
    from pyboy import PyBoy

    # Validate ROM
    rom_path = Path(rom_path)
    if not rom_path.exists():
        print(f"ERROR: ROM not found: {rom_path}")
        sys.exit(1)

    # Setup output path
    if output_state is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("states")
        output_dir.mkdir(exist_ok=True)
        output_state = output_dir / f"save_{timestamp}.state"
    else:
        output_state = Path(output_state)
        output_state.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  POKEMON BLUE - MANUAL PLAY")
    print("=" * 60)
    print(f"\nROM: {rom_path}")
    if load_state:
        print(f"Loading state: {load_state}")
    print(f"Output state: {output_state}")
    print("\n" + "-" * 60)
    print("CONTROLS (in PyBoy window):")
    print("  Arrow Keys: D-Pad (Move)")
    print("  A: A button")
    print("  S: B button")
    print("  Enter: Start")
    print("  Backspace: Select")
    print("  Space: Turbo (hold for fast forward)")
    print("-" * 60)
    print("TO SAVE STATE:")
    print("  Type 'save' in this terminal and press Enter")
    print("  (Note: 's' key is used for B button in game)")
    print("-" * 60)
    print("\nPlay until you have your starter Pokemon, then save!")
    print("=" * 60 + "\n")

    # Initialize PyBoy with SDL2 window (handles input automatically)
    pyboy = PyBoy(str(rom_path), window="SDL2")
    pyboy.set_emulation_speed(1)  # Normal speed

    # Load state if provided
    if load_state:
        load_path = Path(load_state)
        if load_path.exists():
            with open(load_path, "rb") as f:
                pyboy.load_state(f)
            print(f"Loaded state from: {load_path}\n")
        else:
            print(f"WARNING: State file not found: {load_path}")
            print("Starting from ROM instead.\n")

    # Memory addresses
    MAP_ID = 0xD35E
    PLAYER_X = 0xD362
    PLAYER_Y = 0xD361
    BADGES = 0xD356
    PARTY_SIZE = 0xD163
    PARTY_SPECIES = [0xD164, 0xD165, 0xD166, 0xD167, 0xD168, 0xD169]
    PARTY_LEVELS = [0xD18C, 0xD1B8, 0xD1E4, 0xD210, 0xD23C, 0xD268]

    # Tracking
    frame_count = 0
    last_status_frame = 0
    status_interval = 60 * 10  # Every 10 seconds at 60fps
    state_saved = False

    # Flags for inter-thread communication
    save_flag = {"save": False}
    quit_flag = {"quit": False}

    # Start input listener thread
    input_thread = threading.Thread(
        target=input_listener, args=(save_flag, quit_flag), daemon=True
    )
    input_thread.start()

    print("Game running! Controls work in the PyBoy window.")
    print("Type 'save' here and press Enter to save state.\n")

    running = True
    while running and not quit_flag.get("quit", False):
        # Tick emulator (returns False when window closed)
        running = pyboy.tick()
        frame_count += 1

        # Check for save request from terminal
        if save_flag.get("save", False):
            save_flag["save"] = False
            print(f"Saving state to: {output_state}")
            with open(output_state, "wb") as f:
                pyboy.save_state(f)
            print("State saved successfully!")
            state_saved = True
            print(f"\nTo use this state for training:")
            print(f"  python train_blue.py --state {output_state}\n")

        # Print status periodically
        if frame_count - last_status_frame >= status_interval:
            last_status_frame = frame_count

            # Read game state
            map_id = pyboy.memory[MAP_ID]
            player_x = pyboy.memory[PLAYER_X]
            player_y = pyboy.memory[PLAYER_Y]
            badges = pyboy.memory[BADGES]
            party_size = pyboy.memory[PARTY_SIZE]

            # Get party info
            party_info = []
            for i in range(min(party_size, 6)):
                species = pyboy.memory[PARTY_SPECIES[i]]
                level = pyboy.memory[PARTY_LEVELS[i]]
                if species > 0:
                    party_info.append(f"{get_pokemon_name(species)} Lv{level}")

            # Print status
            map_name = get_map_name(map_id)
            badge_count = bin(badges).count("1")

            print(f"[{frame_count // 60}s] {map_name} ({player_x}, {player_y})")
            if party_info:
                print(f"    Party: {', '.join(party_info)}")
            if badge_count > 0:
                print(f"    Badges: {badge_count}")
            print(f"    Type 'save' + Enter to save state")
            print()

    # Signal quit to input thread
    quit_flag["quit"] = True

    # Window closed - ask to save
    print("\n" + "=" * 60)
    print("Game window closed!")
    print("=" * 60)

    if not state_saved:
        try:
            save_now = input("\nSave state before quitting? (y/n): ").strip().lower()
            if save_now in ("y", "yes"):
                print(f"\nSaving state to: {output_state}")
                with open(output_state, "wb") as f:
                    pyboy.save_state(f)
                print("State saved successfully!")
                state_saved = True
            else:
                print("Exiting without saving.")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting without saving.")

    pyboy.stop()

    if state_saved:
        print(f"\n==> State saved to: {output_state}")
        print(f"\nTo use this state for training:")
        print(f"  python train_blue.py --state {output_state}")

    return state_saved


def main():
    parser = argparse.ArgumentParser(
        description="Play Pokemon Blue manually to create save states",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python play_pokemon.py                           # Start fresh
  python play_pokemon.py --rom PokemonBlue.gb      # Specify ROM
  python play_pokemon.py --load states/old.state   # Continue from state
  python play_pokemon.py --output states/new.state # Specify output

Controls (in PyBoy window):
  Arrow Keys: D-Pad    A: A button    S: B button
  Enter: Start         Backspace: Select
  Space: Turbo (fast forward)

To save state: Type 'save' in terminal and press Enter
        """,
    )

    parser.add_argument(
        "--rom",
        type=str,
        default="PokemonBlue.gb",
        help="Path to Pokemon Blue ROM (default: PokemonBlue.gb)",
    )
    parser.add_argument(
        "--load", type=str, default=None, help="Load existing save state"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for save state (default: auto-generated)",
    )

    args = parser.parse_args()

    try:
        play_pokemon(args.rom, args.load, args.output)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")


if __name__ == "__main__":
    main()
