"""
Pokemon Blue Gymnasium Environment
Based on PWhiddy's PokemonRedExperiments and adapted for Pokemon Blue
Uses PyBoy emulator for accurate Game Boy emulation

Features ported from PokemonRed:
- KNN-based exploration reward using hnswlib
- Frame stacking (3 frames)
- Memory visualization strips (level, HP, exploration progress)
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pyboy import PyBoy
from pyboy.utils import WindowEvent
from pathlib import Path
import uuid
from math import floor
from typing import Optional, Dict, Any, Tuple

try:
    import hnswlib

    HAS_HNSWLIB = True
except ImportError:
    HAS_HNSWLIB = False
    print(
        "WARNING: hnswlib not installed. KNN exploration disabled. Install with: pip install hnswlib"
    )

try:
    from einops import rearrange

    HAS_EINOPS = True
except ImportError:
    HAS_EINOPS = False
    print(
        "WARNING: einops not installed. Memory visualization disabled. Install with: pip install einops"
    )

from .reward_calculator import RewardCalculator
from .memory_addresses import MemoryAddresses


class PokemonBlueEnv(gym.Env):
    """
    Gymnasium environment for Pokemon Blue RL training.

    This environment wraps PyBoy emulator and provides:
    - Screen observation (downscaled for efficiency)
    - Discrete action space (D-pad + A/B/Start/Select)
    - Reward shaping for Brock badge progression
    - Memory reading for game state tracking
    - KNN-based exploration reward (like PokemonRed)
    - Frame stacking (3 frames) with memory visualization
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    # Button mappings for PyBoy using WindowEvent
    VALID_ACTIONS = [
        WindowEvent.PRESS_ARROW_DOWN,
        WindowEvent.PRESS_ARROW_LEFT,
        WindowEvent.PRESS_ARROW_RIGHT,
        WindowEvent.PRESS_ARROW_UP,
        WindowEvent.PRESS_BUTTON_A,
        WindowEvent.PRESS_BUTTON_B,
        WindowEvent.PRESS_BUTTON_START,
        WindowEvent.PRESS_BUTTON_SELECT,
    ]

    RELEASE_ACTIONS = [
        WindowEvent.RELEASE_ARROW_DOWN,
        WindowEvent.RELEASE_ARROW_LEFT,
        WindowEvent.RELEASE_ARROW_RIGHT,
        WindowEvent.RELEASE_ARROW_UP,
        WindowEvent.RELEASE_BUTTON_A,
        WindowEvent.RELEASE_BUTTON_B,
        WindowEvent.RELEASE_BUTTON_START,
        WindowEvent.RELEASE_BUTTON_SELECT,
    ]

    def __init__(
        self,
        rom_path: str,
        state_path: Optional[str] = None,
        headless: bool = True,
        max_steps: int = 2048 * 8,
        save_video: bool = False,
        session_path: Optional[str] = None,
        instance_id: Optional[int] = None,
        action_freq: int = 24,
        obs_size: Tuple[int, int] = (36, 40),
        use_grayscale: bool = False,
        normal_speed: bool = False,
        # KNN exploration parameters (from PokemonRed)
        use_screen_explore: bool = True,
        similar_frame_dist: float = 2000.0,
        explore_weight: float = 1.0,
        reward_scale: float = 1.0,
        frame_stacks: int = 3,
        vec_dim: int = 4320,  # 36 * 40 * 3 = 4320
        num_elements: int = 20000,  # max KNN index size
    ):
        """
        Initialize Pokemon Blue environment.

        Args:
            rom_path: Path to Pokemon Blue ROM file (.gb)
            state_path: Path to initial save state (optional, for skipping intro)
            headless: Run without display window
            max_steps: Maximum steps per episode
            save_video: Whether to save video frames
            session_path: Path to save session data
            instance_id: Unique identifier for this environment instance
            action_freq: Number of frames to skip between actions
            obs_size: Observation size (height, width) - downscaled from 144x160
            use_grayscale: Use grayscale observations instead of RGB
            normal_speed: Run at normal game speed (1x) instead of unlimited
            use_screen_explore: Use KNN frame similarity for exploration (vs coordinate-based)
            similar_frame_dist: Distance threshold for adding new frames to KNN index
            explore_weight: Weight multiplier for exploration reward
            reward_scale: Overall reward scaling factor
            frame_stacks: Number of frames to stack (default 3)
            vec_dim: Dimension of frame vector for KNN (obs_height * obs_width * 3)
            num_elements: Maximum number of elements in KNN index
        """
        super().__init__()

        self.rom_path = Path(rom_path)
        self.state_path = Path(state_path) if state_path else None
        self.headless = headless
        self.max_steps = max_steps
        self.save_video = save_video
        self.instance_id = instance_id or uuid.uuid4().hex[:8]
        self.action_freq = action_freq
        self.obs_size = obs_size
        self.use_grayscale = use_grayscale
        self.normal_speed = normal_speed

        # KNN exploration parameters
        self.use_screen_explore = use_screen_explore and HAS_HNSWLIB
        self.similar_frame_dist = similar_frame_dist
        self.explore_weight = explore_weight
        self.reward_scale = reward_scale
        self.frame_stacks = frame_stacks
        self.vec_dim = vec_dim  # obs_size[0] * obs_size[1] * 3
        self.num_elements = num_elements

        # Memory visualization parameters (from PokemonRed)
        self.mem_padding = 2
        self.memory_height = 8
        self.col_steps = 16

        # Calculate output shape with memory strips
        # Output: (frame_stacks * obs_height + 2 * (mem_padding + memory_height), obs_width, 3)
        self.output_shape = (self.obs_size[0], self.obs_size[1], 3)
        self.output_full = (
            self.output_shape[0] * self.frame_stacks
            + 2 * (self.mem_padding + self.memory_height),
            self.output_shape[1],
            self.output_shape[2],
        )

        # Setup session path for saving progress
        if session_path:
            self.session_path = Path(session_path)
            self.session_path.mkdir(parents=True, exist_ok=True)
        else:
            self.session_path = None

        # Initialize PyBoy emulator
        window_type = "null" if headless else "SDL2"
        self.pyboy = PyBoy(
            str(self.rom_path),
            window=window_type,
            sound=False,
        )

        # Set emulation speed (0 = unlimited for training, 1 = normal speed)
        if self.normal_speed:
            self.pyboy.set_emulation_speed(1)  # Normal game speed for watching
        else:
            self.pyboy.set_emulation_speed(0 if headless else 1)

        # Load initial state immediately if provided (don't wait for reset)
        if self.state_path and self.state_path.exists():
            with open(self.state_path, "rb") as f:
                self.pyboy.load_state(f)
            print(f"[Env {self.instance_id}] Loaded state from {self.state_path}")
        else:
            if self.state_path:
                print(
                    f"[Env {self.instance_id}] WARNING: State path '{self.state_path}' does not exist!"
                )
            else:
                print(
                    f"[Env {self.instance_id}] No state path provided, starting from ROM"
                )

        # Define action and observation spaces
        self.action_space = spaces.Discrete(8)

        # Observation: downscaled screen with frame stacking and memory visualization
        if self.use_grayscale:
            self.observation_space = spaces.Box(
                low=0,
                high=255,
                shape=(self.obs_size[0], self.obs_size[1], 1),
                dtype=np.uint8,
            )
        else:
            # Use full output shape with frame stacks + memory strips
            self.observation_space = spaces.Box(
                low=0,
                high=255,
                shape=self.output_full,
                dtype=np.uint8,
            )

        # Initialize reward calculator
        self.reward_calculator = RewardCalculator()

        # Memory addresses helper
        self.mem = MemoryAddresses()

        # Episode tracking
        self.step_count = 0
        self.total_reward = 0.0
        self.episode_count = 0

        # Exploration tracking
        self.visited_coords = set()
        self.visited_maps = set()

        # KNN exploration tracking
        self.knn_index = None
        self.base_explore = 0
        self.levels_satisfied = False

        # Frame stacking arrays
        self.recent_frames = np.zeros(
            (
                self.frame_stacks,
                self.output_shape[0],
                self.output_shape[1],
                self.output_shape[2],
            ),
            dtype=np.uint8,
        )
        self.recent_memory = np.zeros(
            (self.output_shape[1] * self.memory_height, 3), dtype=np.uint8
        )

        # Initialize KNN index if using screen exploration
        if self.use_screen_explore:
            self._init_knn()

        # Video frames for recording
        self.frames = []

        # Previous state for reward calculation
        self.prev_state = None

        # Progress tracking for memory visualization
        self.max_level_sum = 0
        self.max_event_rew = 0

    def _init_knn(self):
        """Initialize KNN index for frame similarity exploration."""
        if not HAS_HNSWLIB:
            return
        self.knn_index = hnswlib.Index(space="l2", dim=self.vec_dim)
        self.knn_index.init_index(
            max_elements=self.num_elements, ef_construction=100, M=16
        )

    def _get_observation(self) -> np.ndarray:
        """
        Get current screen as observation with frame stacking and memory visualization.

        Returns observation in format: (frame_stacks * height + 2 * (padding + mem_height), width, 3)
        with memory strips showing level, HP, and exploration progress.
        """
        # Get screen image from PyBoy (returns RGBA)
        screen = self.pyboy.screen.ndarray

        # Resize to observation size
        from PIL import Image
        from skimage.transform import resize as sk_resize

        # Use skimage resize like PokemonRed for consistency
        game_pixels = (255 * sk_resize(screen[:, :, :3], self.output_shape)).astype(
            np.uint8
        )

        # Store current frame in recent_frames stack
        self.recent_frames[0] = game_pixels

        if self.use_grayscale:
            img = Image.fromarray(screen)
            img = img.resize(
                (self.obs_size[1], self.obs_size[0]), Image.Resampling.BILINEAR
            )
            img = img.convert("L")
            obs = np.array(img, dtype=np.uint8)
            obs = np.expand_dims(obs, axis=-1)
            return obs

        # Build full observation with memory strips and frame stacking
        pad = np.zeros(
            shape=(self.mem_padding, self.output_shape[1], 3), dtype=np.uint8
        )

        # Stack frames using einops if available, otherwise numpy
        if HAS_EINOPS:
            stacked_frames = rearrange(self.recent_frames, "f h w c -> (f h) w c")
        else:
            stacked_frames = np.concatenate(self.recent_frames, axis=0)

        obs = np.concatenate(
            (
                self._create_exploration_memory(),
                pad,
                self._create_recent_memory(),
                pad,
                stacked_frames,
            ),
            axis=0,
        )

        return obs

    def _get_frame_for_knn(self) -> np.ndarray:
        """Get the current frame as a flattened vector for KNN index."""
        return self.recent_frames[0].flatten().astype(np.float32)

    def update_frame_knn_index(self):
        """
        Update KNN index with current frame if sufficiently different.

        Only adds frame if distance to nearest neighbor > similar_frame_dist threshold.
        This rewards exploration of novel visual states.
        """
        if not self.use_screen_explore or self.knn_index is None:
            return

        frame_vec = self._get_frame_for_knn()

        # Check if we've reached level threshold for exploration reset
        level_sum = self._get_levels_sum()
        if level_sum >= 22 and not self.levels_satisfied:
            self.levels_satisfied = True
            self.base_explore = self.knn_index.get_current_count()
            self._init_knn()  # Reset KNN index for second exploration phase

        if self.knn_index.get_current_count() == 0:
            # If index is empty, add current frame
            self.knn_index.add_items(
                frame_vec.reshape(1, -1), np.array([self.knn_index.get_current_count()])
            )
        else:
            # Check for nearest frame and add if current frame is sufficiently different
            labels, distances = self.knn_index.knn_query(frame_vec.reshape(1, -1), k=1)
            if distances[0][0] > self.similar_frame_dist:
                self.knn_index.add_items(
                    frame_vec.reshape(1, -1),
                    np.array([self.knn_index.get_current_count()]),
                )

    def get_knn_reward(self) -> float:
        """
        Calculate exploration reward based on KNN index size.

        Returns weighted exploration reward based on number of unique frames discovered.
        Uses two-phase exploration: pre and post level threshold.
        """
        if not self.use_screen_explore or self.knn_index is None:
            # Fallback to coordinate-based exploration
            return len(self.visited_coords) * 0.005 * self.explore_weight

        pre_rew = self.explore_weight * 0.005
        post_rew = self.explore_weight * 0.01
        cur_size = self.knn_index.get_current_count()
        base = (self.base_explore if self.levels_satisfied else cur_size) * pre_rew
        post = (cur_size if self.levels_satisfied else 0) * post_rew
        return base + post

    def _get_levels_sum(self) -> int:
        """Get sum of all party Pokemon levels, adjusted for starting level."""
        party_levels = []
        for i in range(6):
            level_addr = self.mem.PARTY_LEVEL_1 + (i * self.mem.PARTY_STRUCT_SIZE)
            level = self._read_memory(level_addr)
            if level > 0 and level <= 100:
                party_levels.append(max(level - 2, 0))  # Subtract 2 from each level
        return max(
            sum(party_levels) - 4, 0
        )  # Subtract starting Pokemon level contribution

    def _get_hp_fraction(self) -> float:
        """Get current HP as fraction of max HP."""
        total_hp = 0
        total_max_hp = 0
        max_hp_addrs = self.mem.get_party_max_hp_addresses()
        for i in range(6):
            hp_addr = self.mem.PARTY_HP_1 + (i * self.mem.PARTY_STRUCT_SIZE)
            hp = self._read_memory(hp_addr) * 256 + self._read_memory(hp_addr + 1)
            total_hp += hp
            max_hp = self._read_memory(max_hp_addrs[i]) * 256 + self._read_memory(
                max_hp_addrs[i] + 1
            )
            total_max_hp += max_hp
        return total_hp / max(total_max_hp, 1)

    def _create_exploration_memory(self) -> np.ndarray:
        """
        Create visual memory strip showing level, HP, and exploration progress.

        Returns (memory_height, obs_width, 3) array with RGB progress bars.
        """
        w = self.output_shape[1]
        h = self.memory_height

        def make_reward_channel(r_val):
            """Create a single progress bar channel."""
            col_steps = self.col_steps
            max_r_val = (w - 1) * h * col_steps
            r_val = min(r_val, max_r_val)  # Truncate to max
            row = floor(r_val / (h * col_steps))
            memory = np.zeros(shape=(h, w), dtype=np.uint8)
            memory[:, :row] = 255
            row_covered = row * h * col_steps
            col = floor((r_val - row_covered) / col_steps)
            memory[:col, row] = 255
            col_covered = col * col_steps
            last_pixel = floor(r_val - row_covered - col_covered)
            memory[col, row] = last_pixel * (255 // col_steps)
            return memory

        # Get progress values scaled for visualization
        level_val = self._get_levels_sum() * 100 / self.reward_scale
        hp_val = self._get_hp_fraction() * 2000
        explore_val = (
            self.get_knn_reward() * 150 / (self.explore_weight * self.reward_scale)
        )

        full_memory = np.stack(
            (
                make_reward_channel(level_val),
                make_reward_channel(hp_val),
                make_reward_channel(explore_val),
            ),
            axis=-1,
        )

        # Mark badge progress in last column
        badges = self._read_memory(self.mem.BADGES)
        if bin(badges).count("1") > 0:
            full_memory[:, -1, :] = 255

        return full_memory

    def _create_recent_memory(self) -> np.ndarray:
        """
        Create recent memory visualization strip.

        Returns (memory_height, obs_width, 3) array showing recent reward changes.
        """
        if HAS_EINOPS:
            return rearrange(
                self.recent_memory, "(w h) c -> h w c", h=self.memory_height
            )
        else:
            # Manual reshape without einops
            return self.recent_memory.reshape(
                self.memory_height, self.output_shape[1], 3
            )

    def _bit_count(self, bits: int) -> int:
        """Count number of set bits in a byte."""
        return bin(bits).count("1")

    def _read_bit(self, addr: int, bit: int) -> bool:
        """Read a specific bit from a memory address."""
        return (self._read_memory(addr) >> bit) & 1 == 1

    def get_all_events_reward(self) -> int:
        """
        Count all set event flags for reward calculation.

        Sums up all set bits in the event flags memory range (0xD747-0xD886).
        Excludes museum ticket flag and subtracts base event flags.

        Returns:
            Number of event flags set, adjusted for starting state
        """
        event_flags_start = self.mem.EVENT_FLAGS_START
        event_flags_end = self.mem.EVENT_FLAGS_END
        base_event_flags = 13  # Starting event flags already set

        # Sum all set bits in event flags range
        total_events = sum(
            self._bit_count(self._read_memory(addr))
            for addr in range(event_flags_start, event_flags_end)
        )

        # Exclude museum ticket (0xD754 bit 0) from count
        museum_ticket_set = self._read_bit(self.mem.MUSEUM_TICKET, 0)

        return max(total_events - base_event_flags - int(museum_ticket_set), 0)

    def get_event_reward(self) -> float:
        """
        Calculate event-based exploration reward.

        Updates max event reward and returns the scaled reward value.
        """
        cur_events = self.get_all_events_reward()
        self.max_event_rew = max(cur_events, self.max_event_rew)
        return self.max_event_rew * self.reward_scale

    def _read_memory(self, address: int) -> int:
        """Read a byte from memory."""
        return self.pyboy.memory[address]

    def _read_memory_range(self, start: int, length: int) -> list:
        """Read multiple bytes from memory."""
        return [self.pyboy.memory[start + i] for i in range(length)]

    def _get_game_state(self) -> Dict[str, Any]:
        """Extract relevant game state from memory."""
        state = {}

        # Player position
        state["x"] = self._read_memory(self.mem.PLAYER_X)
        state["y"] = self._read_memory(self.mem.PLAYER_Y)
        state["map_id"] = self._read_memory(self.mem.MAP_ID)

        # Badges (bit flags)
        state["badges"] = self._read_memory(self.mem.BADGES)
        state["has_boulder_badge"] = bool(state["badges"] & 0x01)

        # Party Pokemon levels
        party_levels = []
        for i in range(6):
            level_addr = self.mem.PARTY_LEVEL_1 + (i * self.mem.PARTY_STRUCT_SIZE)
            level = self._read_memory(level_addr)
            if level > 0 and level <= 100:
                party_levels.append(level)
        state["party_levels"] = party_levels
        state["total_level"] = sum(party_levels)
        state["max_level"] = max(party_levels) if party_levels else 0

        # Party HP (current and max)
        party_hp = []
        party_max_hp = []
        max_hp_addrs = self.mem.get_party_max_hp_addresses()
        for i in range(6):
            hp_addr = self.mem.PARTY_HP_1 + (i * self.mem.PARTY_STRUCT_SIZE)
            hp = self._read_memory(hp_addr) * 256 + self._read_memory(hp_addr + 1)
            party_hp.append(hp)

            max_hp = self._read_memory(max_hp_addrs[i]) * 256 + self._read_memory(
                max_hp_addrs[i] + 1
            )
            party_max_hp.append(max_hp)
        state["party_hp"] = party_hp
        state["party_max_hp"] = party_max_hp
        state["total_hp"] = sum(party_hp)
        state["total_max_hp"] = sum(party_max_hp)

        # Pokemon caught count
        state["pokemon_caught"] = self._read_memory(self.mem.POKEMON_CAUGHT_COUNT)

        # Money
        money_bytes = self._read_memory_range(self.mem.MONEY, 3)
        state["money"] = (money_bytes[0] << 16) + (money_bytes[1] << 8) + money_bytes[2]

        # Event flags (for progression tracking)
        state["event_flags"] = self._read_memory_range(self.mem.EVENT_FLAGS, 32)

        # In battle flag
        # D057: 0 = not in battle, 1 = wild battle, 2 = trainer battle
        battle_type = self._read_memory(self.mem.IN_BATTLE)
        state["in_battle"] = battle_type != 0
        state["battle_type"] = battle_type
        # Trainer battle = value 2 (includes rival, gym leaders, all trainers)
        state["is_trainer_battle"] = battle_type == 2

        # ============================================
        # BATTLE DATA - Critical for fast learning!
        # ============================================
        if state["in_battle"]:
            # Player move data
            state["move_power"] = self._read_memory(self.mem.PLAYER_MOVE_POWER)
            state["move_id"] = self._read_memory(self.mem.PLAYER_MOVE_ID)
            state["move_type"] = self._read_memory(self.mem.PLAYER_MOVE_TYPE)
            state["damage_to_deal"] = self._read_memory(self.mem.DAMAGE_TO_DEAL)

            # Enemy Pokemon data - CRUCIAL for damage tracking
            enemy_hp_high = self._read_memory(self.mem.ENEMY_HP_HIGH)
            enemy_hp_low = self._read_memory(self.mem.ENEMY_HP_LOW)
            state["enemy_hp"] = enemy_hp_high * 256 + enemy_hp_low

            enemy_max_hp_high = self._read_memory(self.mem.ENEMY_MAX_HP_HIGH)
            enemy_max_hp_low = self._read_memory(self.mem.ENEMY_MAX_HP_LOW)
            state["enemy_max_hp"] = enemy_max_hp_high * 256 + enemy_max_hp_low

            state["enemy_level"] = self._read_memory(self.mem.ENEMY_LEVEL)
            state["enemy_species"] = self._read_memory(self.mem.ENEMY_SPECIES)
            state["enemy_type_1"] = self._read_memory(self.mem.ENEMY_TYPE_1)
            state["enemy_type_2"] = self._read_memory(self.mem.ENEMY_TYPE_2)
            state["enemy_status"] = self._read_memory(self.mem.ENEMY_STATUS)

            # Active Pokemon data
            active_hp_high = self._read_memory(self.mem.ACTIVE_POKEMON_HP_HIGH)
            active_hp_low = self._read_memory(self.mem.ACTIVE_POKEMON_HP_LOW)
            state["active_pokemon_hp"] = active_hp_high * 256 + active_hp_low

            state["active_pokemon_level"] = self._read_memory(
                self.mem.ACTIVE_POKEMON_LEVEL
            )
            state["active_pokemon_status"] = self._read_memory(
                self.mem.ACTIVE_POKEMON_STATUS
            )

            # Battle turn count
            state["battle_turn"] = self._read_memory(self.mem.BATTLE_TURN_COUNT)

            # Critical hit detection
            state["critical_hit_flag"] = self._read_memory(self.mem.CRITICAL_HIT_FLAG)

            # Stat modifiers (7 = neutral, <7 = lowered, >7 = raised)
            state["player_attack_mod"] = self._read_memory(self.mem.PLAYER_ATTACK_MOD)
            state["player_defense_mod"] = self._read_memory(self.mem.PLAYER_DEFENSE_MOD)
            state["enemy_attack_mod"] = self._read_memory(self.mem.ENEMY_ATTACK_MOD)
            state["enemy_defense_mod"] = self._read_memory(self.mem.ENEMY_DEFENSE_MOD)

        else:
            # Default values when not in battle
            state["move_power"] = 0
            state["move_id"] = 0
            state["move_type"] = 0
            state["damage_to_deal"] = 0
            state["enemy_hp"] = 0
            state["enemy_max_hp"] = 0
            state["enemy_level"] = 0
            state["enemy_species"] = 0
            state["enemy_type_1"] = 0
            state["enemy_type_2"] = 0
            state["enemy_status"] = 0
            state["active_pokemon_hp"] = 0
            state["active_pokemon_level"] = 0
            state["active_pokemon_status"] = 0
            state["battle_turn"] = 0
            state["critical_hit_flag"] = 0
            state["player_attack_mod"] = 7
            state["player_defense_mod"] = 7
            state["enemy_attack_mod"] = 7
            state["enemy_defense_mod"] = 7

        return state

    def _press_button(self, action: int):
        """Press and release a button using WindowEvent."""
        self.pyboy.send_input(self.VALID_ACTIONS[action])
        self.pyboy.tick()
        self.pyboy.send_input(self.RELEASE_ACTIONS[action])

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one action in the environment.

        Args:
            action: Action index (0-7)

        Returns:
            observation, reward, terminated, truncated, info
        """
        self.step_count += 1

        # Execute action using WindowEvent
        self.pyboy.send_input(self.VALID_ACTIONS[action])

        # Tick emulator for action_freq frames
        for _ in range(self.action_freq):
            self.pyboy.tick()

        self.pyboy.send_input(self.RELEASE_ACTIONS[action])

        # Roll recent frames for frame stacking (move current to history)
        self.recent_frames = np.roll(self.recent_frames, 1, axis=0)

        # Get current state
        current_state = self._get_game_state()

        # Track exploration
        coord = (current_state["map_id"], current_state["x"], current_state["y"])
        self.visited_coords.add(coord)
        self.visited_maps.add(current_state["map_id"])

        # Get observation (this updates recent_frames[0] with current frame)
        obs = self._get_observation()

        # Update KNN index with current frame for exploration reward
        self.update_frame_knn_index()

        # Update recent memory visualization (reward progress)
        # Shift memory and add new values
        self.recent_memory = np.roll(self.recent_memory, 3)
        level_val = self._get_levels_sum() * 100 / self.reward_scale
        hp_val = self._get_hp_fraction() * 2000
        explore_val = (
            self.get_knn_reward() * 150 / (self.explore_weight * self.reward_scale)
        )
        self.recent_memory[0, 0] = min(int(level_val * 0.64), 255)  # R: level
        self.recent_memory[0, 1] = min(int(hp_val * 0.64), 255)  # G: HP
        self.recent_memory[0, 2] = min(int(explore_val * 1.28), 255)  # B: explore

        # Calculate reward (includes KNN exploration reward)
        reward = self.reward_calculator.calculate_reward(
            current_state=current_state,
            prev_state=self.prev_state,
            visited_coords=self.visited_coords,
            step_count=self.step_count,
        )

        # Add KNN exploration reward
        if self.use_screen_explore:
            reward += self.get_knn_reward() * 0.1

        # Add event-based reward (progression tracking)
        event_reward = self.get_event_reward()
        if self.prev_state:
            prev_event_rew = self.max_event_rew  # Already updated in get_event_reward
            # Only add delta to avoid double counting
            pass  # event_reward is cumulative max, handled by get_event_reward

        self.total_reward += reward
        self.prev_state = current_state

        # Save frame for video
        if self.save_video:
            self.frames.append(self.pyboy.screen.ndarray.copy())

        # Check termination conditions
        terminated = False
        truncated = False

        # Success: Got Boulder Badge
        if current_state["has_boulder_badge"]:
            terminated = True
            reward += 10000  # Big bonus for achieving goal

        # Truncation: Max steps reached
        if self.step_count >= self.max_steps:
            truncated = True

        # Get full resolution frame for visualization (144x160 RGB)
        full_frame = self.pyboy.screen.ndarray
        # Convert RGBA to RGB
        if full_frame.shape[2] == 4:
            full_frame = full_frame[:, :, :3]

        # Info dict
        info = {
            "step_count": self.step_count,
            "total_reward": self.total_reward,
            "badges": current_state["badges"],
            "has_boulder_badge": current_state["has_boulder_badge"],
            "total_level": current_state["total_level"],
            "max_level": current_state["max_level"],
            "map_id": current_state["map_id"],
            "x": current_state["x"],
            "y": current_state["y"],
            "visited_coords": len(self.visited_coords),
            "visited_maps": len(self.visited_maps),
            "pokemon_caught": current_state["pokemon_caught"],
            "money": current_state["money"],
            "in_battle": current_state["in_battle"],
            "is_trainer_battle": current_state.get("is_trainer_battle", False),
            "battle_type": current_state.get("battle_type", 0),
            "move_power": current_state.get("move_power", 0),
            "frame": full_frame.copy(),  # Full resolution frame for visualization
            # HP tracking for GUI display
            "total_hp": current_state.get("total_hp", 0),
            "total_max_hp": current_state.get("total_max_hp", 1),
            "enemy_hp": current_state.get("enemy_hp", 0),
            "enemy_max_hp": current_state.get("enemy_max_hp", 1),
            # Battle stats from reward calculator
            "battles_won": self.reward_calculator.battle_wins,
            "enemies_defeated": self.reward_calculator.enemies_defeated,
            "total_damage_dealt": self.reward_calculator.total_damage_dealt,
            "critical_hits": self.reward_calculator.critical_hits,
            # KNN exploration stats
            "knn_frames": self.knn_index.get_current_count()
            if self.use_screen_explore and self.knn_index
            else 0,
            "explore_reward": self.get_knn_reward(),
            "levels_sum": self._get_levels_sum(),
            # Event-based progression stats
            "events_completed": self.get_all_events_reward(),
            "event_reward": self.max_event_rew,
        }

        return obs, reward, terminated, truncated, info

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment.

        Args:
            seed: Random seed
            options: Additional options

        Returns:
            observation, info
        """
        super().reset(seed=seed)

        # Save video from previous episode if enabled
        if self.save_video and len(self.frames) > 0 and self.session_path:
            self._save_video()

        # Load initial state if provided
        if self.state_path and self.state_path.exists():
            with open(self.state_path, "rb") as f:
                self.pyboy.load_state(f)
        else:
            # Reset by reloading ROM (slower)
            self.pyboy = PyBoy(
                str(self.rom_path),
                window="null" if self.headless else "SDL2",
                sound=False,
            )
            self.pyboy.set_emulation_speed(0 if self.headless else 1)

        # Reset tracking variables
        self.step_count = 0
        self.total_reward = 0.0
        self.episode_count += 1
        self.visited_coords = set()
        self.visited_maps = set()
        self.frames = []

        # Reset KNN exploration tracking
        self.base_explore = 0
        self.levels_satisfied = False
        if self.use_screen_explore:
            self._init_knn()

        # Reset frame stacking arrays
        self.recent_frames = np.zeros(
            (
                self.frame_stacks,
                self.output_shape[0],
                self.output_shape[1],
                self.output_shape[2],
            ),
            dtype=np.uint8,
        )
        self.recent_memory = np.zeros(
            (self.output_shape[1] * self.memory_height, 3), dtype=np.uint8
        )

        # Reset progress tracking
        self.max_level_sum = 0
        self.max_event_rew = 0

        # Reset reward calculator
        self.reward_calculator.reset()

        # Get initial state
        self.prev_state = self._get_game_state()

        # Get observation
        obs = self._get_observation()

        # Info dict
        info = {
            "episode": self.episode_count,
            "instance_id": self.instance_id,
        }

        return obs, info

    def _save_video(self):
        """Save recorded frames as video."""
        if not self.frames or self.session_path is None:
            return

        try:
            import imageio

            video_path = (
                self.session_path
                / f"episode_{self.episode_count}_{self.instance_id}.mp4"
            )
            imageio.mimsave(str(video_path), self.frames, fps=30)
            print(f"Saved video to {video_path}")
        except ImportError:
            print("imageio not installed, skipping video save")

        self.frames = []

    def render(self) -> Optional[np.ndarray]:
        """Render the current frame."""
        if self.render_mode == "rgb_array":
            return self.pyboy.screen.ndarray.copy()
        return None

    def close(self):
        """Clean up resources."""
        if self.save_video and self.frames:
            self._save_video()
        self.pyboy.stop()

    def get_current_frame(self) -> np.ndarray:
        """Get the current full-resolution frame."""
        return self.pyboy.screen.ndarray.copy()

    def save_state(self, path: str):
        """Save current emulator state."""
        with open(path, "wb") as f:
            self.pyboy.save_state(f)

    def load_state(self, path: str):
        """Load emulator state."""
        with open(path, "rb") as f:
            self.pyboy.load_state(f)
