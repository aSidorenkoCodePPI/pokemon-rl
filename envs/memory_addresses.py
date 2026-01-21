"""
Memory addresses for Pokemon Blue (same as Pokemon Red/Yellow for most values)
Reference: https://datacrystal.romhacking.net/wiki/Pok%C3%A9mon_Red/Blue:RAM_map
"""


class MemoryAddresses:
    """Memory addresses for Pokemon Blue game state."""

    # Player Position
    PLAYER_X = 0xD362  # Player X coordinate on current map
    PLAYER_Y = 0xD361  # Player Y coordinate on current map
    MAP_ID = 0xD35E  # Current map ID

    # Badges
    BADGES = 0xD356  # Badge bit flags (bit 0 = Boulder Badge)

    # Party Pokemon Structure
    # Each Pokemon structure is 44 (0x2C) bytes
    PARTY_COUNT = 0xD163  # Number of Pokemon in party
    PARTY_STRUCT_SIZE = 0x2C

    # Party Pokemon 1 (others offset by PARTY_STRUCT_SIZE)
    PARTY_SPECIES_1 = 0xD164
    PARTY_HP_1 = 0xD16C  # Current HP (2 bytes, big endian)
    PARTY_LEVEL_1 = 0xD18C  # Level
    PARTY_MAX_HP_1 = 0xD18D  # Max HP (2 bytes)
    PARTY_EXP_1 = 0xD179  # Experience (3 bytes)

    # Party Pokemon 1 moves
    PARTY_1_MOVE_1 = 0xD173
    PARTY_1_MOVE_2 = 0xD174
    PARTY_1_MOVE_3 = 0xD175
    PARTY_1_MOVE_4 = 0xD176

    # Party Pokemon base addresses
    PARTY_1_START = 0xD16B
    PARTY_2_START = 0xD197
    PARTY_3_START = 0xD1C3
    PARTY_4_START = 0xD1EF
    PARTY_5_START = 0xD21B
    PARTY_6_START = 0xD247

    # Pokemon caught/seen
    POKEMON_CAUGHT_COUNT = 0xD2F7  # Number of Pokemon caught
    POKEMON_SEEN_COUNT = 0xD2F6  # Number of Pokemon seen
    POKEDEX_OWNED = 0xD2F7  # Pokedex owned flags start
    POKEDEX_SEEN = 0xD30A  # Pokedex seen flags start

    # Money (BCD encoded, 3 bytes)
    MONEY = 0xD347

    # ============================================
    # BATTLE STATE - Critical for fast learning!
    # ============================================
    IN_BATTLE = 0xD057  # Type of battle: 0=no battle, 1=wild, 2=trainer
    BATTLE_TYPE = 0xD057  # Same as above (1=wild, 2=trainer)
    BATTLE_CONTEXT = 0xD05A  # Battle context (normal, safari, old man, etc.)
    BATTLE_TURN_COUNT = 0xCCD5  # Number of turns in current battle

    # Critical/OHKO flags
    CRITICAL_HIT_FLAG = 0xD05E  # 01 = Critical Hit, 02 = OHKO

    # ============================================
    # ENEMY POKEMON DATA - For damage calculation
    # ============================================
    ENEMY_SPECIES = 0xCFD8  # Enemy Pokemon internal ID (also at CFE5)
    ENEMY_HP = 0xCFE6  # Enemy current HP (2 bytes, big endian)
    ENEMY_HP_HIGH = 0xCFE6
    ENEMY_HP_LOW = 0xCFE7
    ENEMY_MAX_HP = 0xCFF4  # Enemy max HP (2 bytes)
    ENEMY_MAX_HP_HIGH = 0xCFF4
    ENEMY_MAX_HP_LOW = 0xCFF5
    ENEMY_LEVEL = 0xCFF3  # Enemy Pokemon level
    ENEMY_STATUS = 0xCFE9  # Enemy status (paralyzed, frozen, etc.)
    ENEMY_TYPE_1 = 0xCFEA  # Enemy type 1
    ENEMY_TYPE_2 = 0xCFEB  # Enemy type 2

    # Enemy moves (for predicting threats)
    ENEMY_MOVE_1 = 0xCFED
    ENEMY_MOVE_2 = 0xCFEE
    ENEMY_MOVE_3 = 0xCFEF
    ENEMY_MOVE_4 = 0xCFF0

    # Enemy stats
    ENEMY_ATTACK = 0xCFF6  # 2 bytes
    ENEMY_DEFENSE = 0xCFF8  # 2 bytes
    ENEMY_SPEED = 0xCFFA  # 2 bytes
    ENEMY_SPECIAL = 0xCFFC  # 2 bytes

    # ============================================
    # PLAYER'S ACTIVE POKEMON IN BATTLE
    # ============================================
    ACTIVE_POKEMON_HP = 0xD015  # Current HP (2 bytes)
    ACTIVE_POKEMON_HP_HIGH = 0xD015
    ACTIVE_POKEMON_HP_LOW = 0xD016
    ACTIVE_POKEMON_STATUS = 0xD018  # Status condition
    ACTIVE_POKEMON_LEVEL = 0xD022  # Level
    ACTIVE_POKEMON_MAX_HP = 0xD023  # Max HP (2 bytes)

    # Active Pokemon stats in battle (can be modified by stat changes)
    ACTIVE_ATTACK = 0xD025  # 2 bytes
    ACTIVE_DEFENSE = 0xD027  # 2 bytes
    ACTIVE_SPEED = 0xD029  # 2 bytes
    ACTIVE_SPECIAL = 0xD02B  # 2 bytes

    # ============================================
    # MOVE INFORMATION (during battle)
    # ============================================
    # Enemy move data
    ENEMY_MOVE_ID = 0xCFCC  # Enemy move being used
    ENEMY_MOVE_EFFECT = 0xCFCD
    ENEMY_MOVE_POWER = 0xCFCE
    ENEMY_MOVE_TYPE = 0xCFCF
    ENEMY_MOVE_ACCURACY = 0xCFD0

    # Player move data
    PLAYER_MOVE_ID = 0xCFD2  # ID of move player is about to use
    PLAYER_MOVE_EFFECT = 0xCFD3  # Effect (10h = coins scatter, etc.)
    PLAYER_MOVE_POWER = 0xCFD4  # Power of move (0 = status move)
    PLAYER_MOVE_TYPE = 0xCFD5  # Type of move
    PLAYER_MOVE_ACCURACY = 0xCFD6
    PLAYER_MOVE_MAX_PP = 0xCFD7

    # Damage calculation result
    DAMAGE_TO_DEAL = 0xD0D8  # Amount of damage the attack is about to do

    # ============================================
    # STAT MODIFIERS (crucial for battle strategy)
    # ============================================
    # 7 = no modifier, <7 = lowered, >7 = raised
    PLAYER_ATTACK_MOD = 0xCD1A
    PLAYER_DEFENSE_MOD = 0xCD1B
    PLAYER_SPEED_MOD = 0xCD1C
    PLAYER_SPECIAL_MOD = 0xCD1D
    PLAYER_ACCURACY_MOD = 0xCD1E
    PLAYER_EVASION_MOD = 0xCD1F

    ENEMY_ATTACK_MOD = 0xCD2E
    ENEMY_DEFENSE_MOD = 0xCD2F
    ENEMY_SPEED_MOD = 0xCD30
    ENEMY_SPECIAL_MOD = 0xCD31
    ENEMY_ACCURACY_MOD = 0xCD32
    ENEMY_EVASION_MOD = 0xCD33

    # ============================================
    # BATTLE STATUS FLAGS
    # ============================================
    # D062: Player battle status 1
    # bit 0=Bide, 1=Thrash, 2=Multi-hit, 3=Flinch, 4=Charging, 5=Multi-turn, 6=Fly/Dig, 7=Confusion
    PLAYER_BATTLE_STATUS_1 = 0xD062
    # D063: Player battle status 2
    # bit 0=X Accuracy, 1=Mist, 2=Focus Energy, 4=Substitute, 5=Recharge, 6=Rage, 7=Leech Seed
    PLAYER_BATTLE_STATUS_2 = 0xD063
    # D064: Player battle status 3
    # bit 0=Toxic, 1=Light Screen, 2=Reflect, 3=Transformed
    PLAYER_BATTLE_STATUS_3 = 0xD064

    # Enemy battle status flags (same structure)
    ENEMY_BATTLE_STATUS_1 = 0xD067
    ENEMY_BATTLE_STATUS_2 = 0xD068
    ENEMY_BATTLE_STATUS_3 = 0xD069

    # Confusion/Toxic counters
    PLAYER_CONFUSION_COUNTER = 0xD06B
    PLAYER_TOXIC_COUNTER = 0xD06C
    ENEMY_CONFUSION_COUNTER = 0xD070
    ENEMY_TOXIC_COUNTER = 0xD071

    # Player's selected action in battle menu
    BATTLE_MENU_CURSOR = 0xCC2B  # Current cursor position in battle menu
    SELECTED_MOVE_INDEX = 0xCC2E  # Index of selected move (0-3)
    MOVE_MENU_TYPE = 0xCCDB  # 0=regular, 1=mimic, etc.

    # Which Pokemon is sent out
    ACTIVE_POKEMON_INDEX = 0xCC2F  # Index in party of Pokemon currently battling

    # ============================================
    # EVENT FLAGS (progression tracking)
    # ============================================
    EVENT_FLAGS_START = 0xD747  # Event flags start
    EVENT_FLAGS_END = 0xD886  # Event flags end (320 bytes total)
    EVENT_FLAGS = 0xD747  # Alias for compatibility

    # Key event flag addresses
    GOT_STARTER = 0xD74B  # Bit 2 = got starter Pokemon
    GOT_POKEDEX = 0xD74B  # Bit 5 = got Pokedex
    BEAT_BROCK = 0xD755  # Bit 7 = beat Brock
    BEAT_MISTY = 0xD75E  # Bit 7 = beat Misty
    BEAT_LT_SURGE = 0xD773  # Bit 7 = beat Lt. Surge
    BEAT_ERIKA = 0xD77C  # Bit 1 = beat Erika
    BEAT_KOGA = 0xD792  # Bit 1 = beat Koga
    BEAT_SABRINA = 0xD7B3  # Bit 1 = beat Sabrina
    BEAT_BLAINE = 0xD79A  # Bit 1 = beat Blaine
    BEAT_GIOVANNI = 0xD751  # Bit 1 = beat Giovanni (Viridian Gym)

    # Museum ticket for Pewter Museum
    MUSEUM_TICKET = 0xD754

    # Items
    ITEM_COUNT = 0xD31D  # Number of items in bag
    ITEMS_START = 0xD31E  # Items array start

    # Text/Menu state
    TEXT_PROGRESS = 0xC4F2  # Text box progress
    MENU_STATE = 0xCC26  # Current menu state

    # ============================================
    # MAP IDs for progression tracking
    # ============================================
    MAP_PALLET_TOWN = 0x00
    MAP_VIRIDIAN_CITY = 0x01
    MAP_PEWTER_CITY = 0x02
    MAP_CERULEAN_CITY = 0x03
    MAP_ROUTE_1 = 0x0C
    MAP_ROUTE_2 = 0x0D
    MAP_ROUTE_22 = 0x21
    MAP_VIRIDIAN_FOREST = 0x33
    MAP_PEWTER_GYM = 0x36
    MAP_OAKS_LAB = 0x28
    MAP_PLAYER_HOUSE_1F = 0x25
    MAP_PLAYER_HOUSE_2F = 0x26
    MAP_RIVAL_HOUSE = 0x27

    # ============================================
    # POKEMON TYPE CONSTANTS (for type effectiveness)
    # ============================================
    TYPE_NORMAL = 0x00
    TYPE_FIGHTING = 0x01
    TYPE_FLYING = 0x02
    TYPE_POISON = 0x03
    TYPE_GROUND = 0x04
    TYPE_ROCK = 0x05
    TYPE_BUG = 0x07
    TYPE_GHOST = 0x08
    TYPE_FIRE = 0x14
    TYPE_WATER = 0x15
    TYPE_GRASS = 0x16
    TYPE_ELECTRIC = 0x17
    TYPE_PSYCHIC = 0x18
    TYPE_ICE = 0x19
    TYPE_DRAGON = 0x1A

    # Progress milestones (composite checks)
    @staticmethod
    def get_party_level_addresses():
        """Get list of addresses for party Pokemon levels."""
        base_addresses = [0xD18C, 0xD1B8, 0xD1E4, 0xD210, 0xD23C, 0xD268]
        return base_addresses

    @staticmethod
    def get_party_hp_addresses():
        """Get list of addresses for party Pokemon current HP."""
        base_addresses = [0xD16C, 0xD198, 0xD1C4, 0xD1F0, 0xD21C, 0xD248]
        return base_addresses

    @staticmethod
    def get_party_species_addresses():
        """Get list of addresses for party Pokemon species."""
        return [0xD164, 0xD165, 0xD166, 0xD167, 0xD168, 0xD169]

    @staticmethod
    def get_party_max_hp_addresses():
        """Get list of addresses for party Pokemon max HP."""
        return [0xD18D, 0xD1B9, 0xD1E5, 0xD211, 0xD23D, 0xD269]


# Map progression milestones (map_id -> milestone value)
MAP_PROGRESS = {
    0x00: 0,  # Pallet Town
    0x25: 0,  # Player House 1F
    0x26: 0,  # Player House 2F
    0x28: 1,  # Oak's Lab
    0x0C: 2,  # Route 1
    0x01: 3,  # Viridian City
    0x0D: 4,  # Route 2 (south)
    0x33: 5,  # Viridian Forest
    0x02: 6,  # Pewter City
    0x36: 7,  # Pewter Gym
}

# Coordinates that indicate progress toward Brock
PROGRESS_CHECKPOINTS = [
    (0x28, 4, 6),  # Oak's Lab - near Oak
    (0x0C, 10, 10),  # Route 1 - midpoint
    (0x01, 20, 20),  # Viridian City - center
    (0x33, 17, 10),  # Viridian Forest - entrance
    (0x33, 1, 19),  # Viridian Forest - exit
    (0x02, 20, 20),  # Pewter City - center
    (0x36, 4, 1),  # Pewter Gym - near Brock
]

# Type effectiveness for Brock's Pokemon (Rock/Ground)
# Super effective against Rock: Water, Grass, Fighting, Ground
# Super effective against Ground: Water, Grass, Ice
BROCK_WEAKNESS_TYPES = {
    0x15,  # Water - 4x effective against Rock/Ground
    0x16,  # Grass - 4x effective against Rock/Ground
    0x01,  # Fighting - 2x effective against Rock
    0x04,  # Ground - 2x effective against Rock
    0x19,  # Ice - 2x effective against Ground
}


# Map progression milestones (map_id -> milestone value)
MAP_PROGRESS = {
    0x00: 0,  # Pallet Town
    0x25: 0,  # Player House 1F
    0x26: 0,  # Player House 2F
    0x28: 1,  # Oak's Lab
    0x0C: 2,  # Route 1
    0x01: 3,  # Viridian City
    0x0D: 4,  # Route 2 (south)
    0x33: 5,  # Viridian Forest
    0x02: 6,  # Pewter City
    0x36: 7,  # Pewter Gym
}

# Coordinates that indicate progress toward Brock
PROGRESS_CHECKPOINTS = [
    (0x28, 4, 6),  # Oak's Lab - near Oak
    (0x0C, 10, 10),  # Route 1 - midpoint
    (0x01, 20, 20),  # Viridian City - center
    (0x33, 17, 10),  # Viridian Forest - entrance
    (0x33, 1, 19),  # Viridian Forest - exit
    (0x02, 20, 20),  # Pewter City - center
    (0x36, 4, 1),  # Pewter Gym - near Brock
]
