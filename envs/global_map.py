# adapted from https://github.com/thatguy11325/pokemonred_puffer/blob/main/pokemonred_puffer/global_map.py

import os
import json

# Try to load the full map data (226 regions with tile sizes) first, fall back to basic
MAP_PATH_FULL = os.path.join(
    os.path.dirname(__file__), "..", "assets", "map_data_full.json"
)
MAP_PATH_BASIC = os.path.join(
    os.path.dirname(__file__), "..", "assets", "map_data.json"
)

# Use full map if available, otherwise use basic
if os.path.exists(MAP_PATH_FULL):
    MAP_PATH = MAP_PATH_FULL
else:
    MAP_PATH = MAP_PATH_BASIC

PAD = 20
GLOBAL_MAP_SHAPE = (444 + PAD * 2, 436 + PAD * 2)
MAP_ROW_OFFSET = PAD
MAP_COL_OFFSET = PAD

with open(MAP_PATH) as map_data:
    _raw_data = json.load(map_data)
    # Handle both formats: {"regions": {...}} (dict) or {"regions": [...]} (list)
    if "regions" in _raw_data:
        regions = _raw_data["regions"]
        if isinstance(regions, dict):
            # Pokemon Blue format: {"0": {"name": ..., "x": ..., "y": ...}, ...}
            MAP_DATA = {
                int(k): {"coordinates": [v["x"], v["y"]], "name": v["name"]}
                for k, v in regions.items()
            }
        else:
            # Pokemon Red format: [{"id": "0", "coordinates": [...], "tileSize": [...], ...}, ...]
            MAP_DATA = {int(e["id"]): e for e in regions}
    else:
        MAP_DATA = {}


def local_to_global(r: int, c: int, map_n: int):
    """
    Convert local map coordinates to global map coordinates.

    Args:
        r: Row position in local map
        c: Column position in local map
        map_n: Map ID number

    Returns:
        Tuple of (global_row, global_col) coordinates
    """
    try:
        coords = MAP_DATA[map_n]["coordinates"]
        if isinstance(coords, list):
            map_x, map_y = coords[0], coords[1]
        else:
            map_x, map_y = coords["x"], coords["y"]

        gy = r + map_y + MAP_ROW_OFFSET
        gx = c + map_x + MAP_COL_OFFSET

        if 0 <= gy < GLOBAL_MAP_SHAPE[0] and 0 <= gx < GLOBAL_MAP_SHAPE[1]:
            return gy, gx
        print(f"coord out of bounds! global: ({gx}, {gy}) game: ({r}, {c}, {map_n})")
        return GLOBAL_MAP_SHAPE[0] // 2, GLOBAL_MAP_SHAPE[1] // 2
    except KeyError:
        print(f"Map id {map_n} not found in map_data.json.")
        return GLOBAL_MAP_SHAPE[0] // 2, GLOBAL_MAP_SHAPE[1] // 2


def get_map_name(map_n: int) -> str:
    """Get the name of a map by its ID."""
    try:
        return MAP_DATA[map_n].get("name", f"Unknown Map {map_n}")
    except KeyError:
        return f"Unknown Map {map_n}"


def get_tile_size(map_n: int) -> tuple:
    """
    Get the tile size (width, height) of a map region.

    Args:
        map_n: Map ID number

    Returns:
        Tuple of (width, height) in tiles, or (20, 18) as default
    """
    try:
        tile_size = MAP_DATA[map_n].get("tileSize", [20, 18])
        if isinstance(tile_size, list):
            return tuple(tile_size)
        return (20, 18)
    except KeyError:
        return (20, 18)


def get_all_map_ids() -> list:
    """Get a list of all map IDs in the map data."""
    return sorted(MAP_DATA.keys())


def get_map_count() -> int:
    """Get the total number of maps in the map data."""
    return len(MAP_DATA)
