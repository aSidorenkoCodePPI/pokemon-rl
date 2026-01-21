"""
Reward Calculator for Pokemon Blue RL Training - OPTIMIZED FOR FAST BATTLE LEARNING

Implements dense reward shaping focused on:
1. Immediate feedback for battle actions (damage dealt, enemy HP loss)
2. XP/Level gain rewards
3. Battle efficiency bonuses
4. Type effectiveness awareness for Brock

Key insight: The agent needs IMMEDIATE feedback during battles to learn quickly.
Waiting until battle end to give rewards is too sparse for fast learning.
"""

from typing import Dict, Any, Set, Optional
import numpy as np

from .memory_addresses import MAP_PROGRESS, PROGRESS_CHECKPOINTS, BROCK_WEAKNESS_TYPES


class RewardCalculator:
    """
    Calculates shaped rewards for Pokemon Blue training.

    OPTIMIZED for fast battle learning with dense per-step rewards.

    Reward components (in order of importance for battles):
    1. DAMAGE DEALT: Immediate reward for dealing damage to enemy
    2. ENEMY DEFEATED: Bonus for KOing enemy Pokemon
    3. LEVEL UP: Reward for gaining levels (XP from battles)
    4. BATTLE EFFICIENCY: Quick wins are better
    5. HP MANAGEMENT: Avoid taking damage
    6. MOVE SELECTION: Use damage moves, not status moves
    7. EXPLORATION: Find new areas
    8. GOAL: Boulder Badge = massive bonus
    """

    def __init__(
        self,
        # === BATTLE REWARDS (most important for fast learning) ===
        damage_dealt_weight: float = 1.0,  # NEW: Reward per % of enemy HP dealt
        enemy_ko_weight: float = 10.0,  # NEW: Reward for KOing an enemy
        critical_hit_bonus: float = 2.0,  # NEW: Bonus for critical hits
        # === LEVELING (critical for beating Brock) ===
        level_weight: float = 5.0,  # Increased: each level matters a lot
        xp_weight: float = 0.01,  # NEW: Small reward for XP gained
        # === BATTLE ENGAGEMENT ===
        battle_step_reward: float = 0.05,  # Reduced: small reward for being in battle
        damage_move_reward: float = 0.3,  # Reward for selecting damage moves
        status_move_penalty: float = -0.2,  # Penalty for status moves early game
        # === BATTLE OUTCOMES ===
        battle_win_weight: float = 5.0,  # Reward for winning any battle
        trainer_win_bonus: float = 10.0,  # Extra bonus for trainer battles
        # === SURVIVAL ===
        hp_loss_penalty: float = -0.5,  # Penalty per % HP lost
        blackout_penalty: float = -20.0,  # NEW: Big penalty for losing all Pokemon
        # === EXPLORATION ===
        exploration_weight: float = 0.02,  # Reward per new coordinate
        progress_weight: float = 5.0,  # Reward for map milestones
        pokemon_caught_weight: float = 3.0,
        # === GOAL ===
        badge_reward: float = 10000.0,
        # === EFFICIENCY ===
        step_penalty: float = -0.0001,  # Tiny penalty to encourage efficiency
    ):
        """Initialize reward calculator with battle-optimized weights."""
        # Battle rewards
        self.damage_dealt_weight = damage_dealt_weight
        self.enemy_ko_weight = enemy_ko_weight
        self.critical_hit_bonus = critical_hit_bonus

        # Leveling
        self.level_weight = level_weight
        self.xp_weight = xp_weight

        # Battle engagement
        self.battle_step_reward = battle_step_reward
        self.damage_move_reward = damage_move_reward
        self.status_move_penalty = status_move_penalty

        # Battle outcomes
        self.battle_win_weight = battle_win_weight
        self.trainer_win_bonus = trainer_win_bonus

        # Survival
        self.hp_loss_penalty = hp_loss_penalty
        self.blackout_penalty = blackout_penalty

        # Exploration
        self.exploration_weight = exploration_weight
        self.progress_weight = progress_weight
        self.pokemon_caught_weight = pokemon_caught_weight

        # Goal
        self.badge_reward = badge_reward

        # Efficiency
        self.step_penalty = step_penalty

        # === Tracking state ===
        self.max_progress = 0
        self.max_total_level = 0
        self.max_pokemon_caught = 0
        self.visited_milestones = set()
        self.prev_coords_count = 0

        # Battle tracking
        self.battle_wins = 0
        self.trainer_battles_won = 0
        self.enemies_defeated = 0
        self.total_damage_dealt = 0
        self.damage_moves_used = 0
        self.status_moves_used = 0
        self.critical_hits = 0

        # Per-battle tracking (reset when battle ends)
        self.last_enemy_hp = 0
        self.last_enemy_max_hp = 0
        self.last_move_power = 0
        self.battle_start_hp = 0
        self.current_battle_turn = 0

    def reset(self):
        """Reset tracking state for new episode."""
        self.max_progress = 0
        self.max_total_level = 0
        self.max_pokemon_caught = 0
        self.visited_milestones = set()
        self.prev_coords_count = 0

        self.battle_wins = 0
        self.trainer_battles_won = 0
        self.enemies_defeated = 0
        self.total_damage_dealt = 0
        self.damage_moves_used = 0
        self.status_moves_used = 0
        self.critical_hits = 0

        self.last_enemy_hp = 0
        self.last_enemy_max_hp = 0
        self.last_move_power = 0
        self.battle_start_hp = 0
        self.current_battle_turn = 0

    def calculate_reward(
        self,
        current_state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]],
        visited_coords: Set[tuple],
        step_count: int,
    ) -> float:
        """
        Calculate total reward for current step.

        OPTIMIZED for fast battle learning with immediate feedback.
        """
        reward = 0.0

        # ============================================
        # 1. STEP PENALTY (encourages efficiency)
        # ============================================
        reward += self.step_penalty

        # ============================================
        # 2. EXPLORATION REWARD
        # ============================================
        new_coords = len(visited_coords) - self.prev_coords_count
        if new_coords > 0:
            reward += new_coords * self.exploration_weight
        self.prev_coords_count = len(visited_coords)

        # ============================================
        # 3. LEVEL PROGRESSION (critical for Brock)
        # ============================================
        current_level = current_state.get("total_level", 0)
        if current_level > self.max_total_level:
            level_gain = current_level - self.max_total_level
            reward += level_gain * self.level_weight
            self.max_total_level = current_level

        # ============================================
        # 4. MAP PROGRESS REWARD
        # ============================================
        map_id = current_state.get("map_id", 0)
        if map_id in MAP_PROGRESS:
            progress = MAP_PROGRESS[map_id]
            if progress > self.max_progress:
                reward += (progress - self.max_progress) * self.progress_weight
                self.max_progress = progress

        # Checkpoint rewards
        x, y = current_state.get("x", 0), current_state.get("y", 0)
        for checkpoint in PROGRESS_CHECKPOINTS:
            if (
                map_id,
                x,
                y,
            ) == checkpoint and checkpoint not in self.visited_milestones:
                reward += self.progress_weight * 2
                self.visited_milestones.add(checkpoint)

        # ============================================
        # 5. POKEMON CAUGHT REWARD
        # ============================================
        caught = current_state.get("pokemon_caught", 0)
        if caught > self.max_pokemon_caught:
            reward += (caught - self.max_pokemon_caught) * self.pokemon_caught_weight
            self.max_pokemon_caught = caught

        # ============================================
        # 6. BATTLE REWARDS (MAIN OPTIMIZATION)
        # ============================================
        in_battle = current_state.get("in_battle", False)
        was_in_battle = prev_state.get("in_battle", False) if prev_state else False

        if in_battle:
            reward += self._calculate_battle_rewards(current_state, prev_state)

        # Battle just ended
        if prev_state and was_in_battle and not in_battle:
            reward += self._calculate_battle_end_rewards(current_state, prev_state)
            # Reset battle tracking
            self.last_enemy_hp = 0
            self.last_enemy_max_hp = 0
            self.last_move_power = 0
            self.current_battle_turn = 0

        # ============================================
        # 7. HP MANAGEMENT (outside of battle)
        # ============================================
        if not in_battle and prev_state is not None:
            prev_hp = prev_state.get("total_hp", 0)
            current_hp = current_state.get("total_hp", 0)
            if current_hp < prev_hp and prev_hp > 0:
                hp_loss_pct = (prev_hp - current_hp) / prev_hp
                reward += self.hp_loss_penalty * hp_loss_pct

            # Blackout penalty (all Pokemon fainted)
            if current_hp == 0 and prev_hp > 0:
                reward += self.blackout_penalty

        # ============================================
        # 8. BADGE REWARD (main goal)
        # ============================================
        if current_state.get("has_boulder_badge", False):
            reward += self.badge_reward

        return reward

    def _calculate_battle_rewards(
        self,
        current_state: Dict[str, Any],
        prev_state: Optional[Dict[str, Any]],
    ) -> float:
        """
        Calculate immediate battle rewards.

        This is the KEY for fast learning - give immediate feedback
        for every action in battle.
        """
        reward = 0.0

        # Small reward for being in battle (encourages fighting)
        reward += self.battle_step_reward

        enemy_hp = current_state.get("enemy_hp", 0)
        enemy_max_hp = current_state.get("enemy_max_hp", 1)

        # ============================================
        # A. DAMAGE DEALT REWARD (most important!)
        # ============================================
        if prev_state and prev_state.get("in_battle", False):
            prev_enemy_hp = prev_state.get("enemy_hp", 0)

            # Track enemy max HP at battle start
            if self.last_enemy_max_hp == 0 and enemy_max_hp > 0:
                self.last_enemy_max_hp = enemy_max_hp
                self.last_enemy_hp = enemy_hp

            # Calculate damage dealt this step
            if prev_enemy_hp > enemy_hp and enemy_hp >= 0:
                damage_dealt = prev_enemy_hp - enemy_hp

                # Reward proportional to % of enemy HP dealt
                # This gives immediate feedback for effective attacks
                if self.last_enemy_max_hp > 0:
                    damage_pct = damage_dealt / self.last_enemy_max_hp
                    reward += damage_pct * self.damage_dealt_weight * 100
                    self.total_damage_dealt += damage_dealt

                    # Extra reward for overkill (enemy KO)
                    if enemy_hp == 0 and prev_enemy_hp > 0:
                        reward += self.enemy_ko_weight
                        self.enemies_defeated += 1
                        # Reset enemy tracking for next Pokemon
                        self.last_enemy_max_hp = 0
                        self.last_enemy_hp = 0

            self.last_enemy_hp = enemy_hp

        # ============================================
        # B. CRITICAL HIT BONUS
        # ============================================
        crit_flag = current_state.get("critical_hit_flag", 0)
        if crit_flag == 1:  # Critical hit
            reward += self.critical_hit_bonus
            self.critical_hits += 1

        # ============================================
        # C. MOVE SELECTION REWARD
        # ============================================
        move_power = current_state.get("move_power", 0)
        if move_power != self.last_move_power:
            if move_power > 0:
                # Damage move - reward proportional to power
                # Normalize around typical move power (40)
                power_factor = min(move_power / 40.0, 2.0)  # Cap at 2x
                reward += self.damage_move_reward * power_factor
                self.damage_moves_used += 1
            elif move_power == 0 and self.last_move_power != 0:
                # Status move (Growl, Tail Whip, etc.) - discourage early game
                reward += self.status_move_penalty
                self.status_moves_used += 1

            self.last_move_power = move_power

        # ============================================
        # D. HP LOSS IN BATTLE
        # ============================================
        if prev_state:
            prev_active_hp = prev_state.get("active_pokemon_hp", 0)
            current_active_hp = current_state.get("active_pokemon_hp", 0)

            if current_active_hp < prev_active_hp and prev_active_hp > 0:
                hp_loss_pct = (prev_active_hp - current_active_hp) / prev_active_hp
                # Smaller penalty in battle since some damage is unavoidable
                reward += self.hp_loss_penalty * hp_loss_pct * 0.5

        # ============================================
        # E. TRACK BATTLE TURNS
        # ============================================
        battle_turn = current_state.get("battle_turn", 0)
        if battle_turn > self.current_battle_turn:
            self.current_battle_turn = battle_turn

        return reward

    def _calculate_battle_end_rewards(
        self,
        current_state: Dict[str, Any],
        prev_state: Dict[str, Any],
    ) -> float:
        """
        Calculate rewards when a battle ends.
        """
        reward = 0.0

        current_hp = current_state.get("total_hp", 0)
        was_trainer_battle = prev_state.get("is_trainer_battle", False)

        # Win condition: HP > 0 after battle
        if current_hp > 0:
            reward += self.battle_win_weight
            self.battle_wins += 1

            # Extra reward for trainer battles (more XP, required for progress)
            if was_trainer_battle:
                reward += self.trainer_win_bonus
                self.trainer_battles_won += 1

            # EFFICIENCY BONUS: Reward for quick wins
            # Fewer turns = better (more efficient farming)
            if self.current_battle_turn > 0:
                # Bonus for winning in few turns (1-3 turns is excellent)
                if self.current_battle_turn <= 2:
                    reward += 3.0  # Quick KO bonus
                elif self.current_battle_turn <= 4:
                    reward += 1.5  # Good efficiency
        else:
            # Lost the battle (blacked out)
            reward += self.blackout_penalty

        return reward

    def get_progress_summary(self) -> Dict[str, Any]:
        """Get summary of progress metrics."""
        return {
            "max_progress": self.max_progress,
            "max_total_level": self.max_total_level,
            "max_pokemon_caught": self.max_pokemon_caught,
            "visited_milestones": len(self.visited_milestones),
            "coords_explored": self.prev_coords_count,
            "battle_wins": self.battle_wins,
            "trainer_battles_won": self.trainer_battles_won,
            "enemies_defeated": self.enemies_defeated,
            "total_damage_dealt": self.total_damage_dealt,
            "damage_moves_used": self.damage_moves_used,
            "status_moves_used": self.status_moves_used,
            "critical_hits": self.critical_hits,
        }


class CurriculumRewardCalculator(RewardCalculator):
    """
    Extends RewardCalculator with curriculum learning support.

    Phase 1 (Early): Focus on exploration and basic battles
    Phase 2 (Mid): Focus on leveling and efficient farming
    Phase 3 (Late): Focus on trainer battles and badge
    """

    def __init__(self, generation: int = 0, max_generations: int = 100, **kwargs):
        """
        Initialize with curriculum parameters.
        """
        super().__init__(**kwargs)

        self.generation = generation
        self.max_generations = max_generations

        # Adjust weights based on generation progress
        progress_ratio = min(generation / max(max_generations, 1), 1.0)

        # Early: high exploration, high battle engagement
        # Mid: high leveling, moderate exploration
        # Late: high goal focus, efficient battles

        if progress_ratio < 0.3:
            # Phase 1: Exploration + Basic Combat
            self.exploration_weight *= 1.5
            self.damage_dealt_weight *= 1.2
            self.battle_step_reward *= 1.5
        elif progress_ratio < 0.7:
            # Phase 2: Leveling + Efficiency
            self.level_weight *= 1.5
            self.enemy_ko_weight *= 1.3
            self.exploration_weight *= 0.8
        else:
            # Phase 3: Goal Focus
            self.progress_weight *= 2.0
            self.trainer_win_bonus *= 1.5
            self.exploration_weight *= 0.5

    def set_generation(self, generation: int):
        """Update generation and recalculate weights."""
        self.__init__(
            generation=generation,
            max_generations=self.max_generations,
        )
