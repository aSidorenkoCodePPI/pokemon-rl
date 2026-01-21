"""
Pokemon Blue RL Training Script

Clean training script based on PokemonRed's run_baseline_parallel_fast.py
Uses SB3's PPO with parallel environments for efficient training.

Usage:
    python train_blue.py --rom PokemonBlue.gb --state states/has_starter.state
    python train_blue.py --rom PokemonBlue.gb --num-cpu 8 --device cuda
    python train_blue.py --checkpoint session_xyz/poke_1000000_steps.zip
"""

import os
import sys
from pathlib import Path
from os.path import exists
import uuid
import argparse

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList

from envs.pokemon_blue_env import PokemonBlueEnv
from training.tensorboard_callback import TensorboardCallback


def make_env(rank: int, config: dict, seed: int = 0):
    """
    Create a single environment instance.

    Args:
        rank: Environment index
        config: Environment configuration dict
        seed: Random seed base
    """

    def _init():
        env = PokemonBlueEnv(
            rom_path=config["rom_path"],
            state_path=config.get("state_path"),
            headless=config.get("headless", True),
            max_steps=config.get("max_steps", 20480),
            session_path=str(config.get("session_path", "session")),
            instance_id=rank,
            action_freq=config.get("action_freq", 24),
            obs_size=config.get("obs_size", (36, 40)),
            use_grayscale=config.get("use_grayscale", False),
            # KNN exploration settings (from PokemonRed)
            use_screen_explore=config.get("use_screen_explore", True),
            similar_frame_dist=config.get("sim_frame_dist", 2_000_000.0),
            explore_weight=config.get("explore_weight", 3.0),
            reward_scale=config.get("reward_scale", 4.0),
            frame_stacks=config.get("frame_stacks", 3),
        )
        env.reset(seed=(seed + rank))
        return env

    set_random_seed(seed)
    return _init


def main():
    parser = argparse.ArgumentParser(description="Pokemon Blue RL Training")

    # Required paths
    parser.add_argument(
        "--rom",
        type=str,
        default="PokemonBlue.gb",
        help="Path to Pokemon Blue ROM (.gb)",
    )
    parser.add_argument(
        "--state", type=str, default=None, help="Path to initial save state (optional)"
    )

    # Training settings
    parser.add_argument(
        "--num-cpu",
        type=int,
        default=16,
        help="Number of parallel environments (default: 16)",
    )
    parser.add_argument(
        "--ep-length",
        type=int,
        default=20480,
        help="Episode length in steps (default: 20480 = 2048*10)",
    )
    parser.add_argument(
        "--total-episodes",
        type=int,
        default=5000,
        help="Total episodes to train (default: 5000)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=128, help="PPO batch size (default: 128)"
    )
    parser.add_argument(
        "--n-epochs", type=int, default=3, help="PPO epochs per rollout (default: 3)"
    )
    parser.add_argument(
        "--gamma", type=float, default=0.998, help="Discount factor (default: 0.998)"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2.5e-4,
        help="Learning rate (default: 2.5e-4)",
    )

    # Environment settings
    parser.add_argument(
        "--action-freq", type=int, default=24, help="Frames per action (default: 24)"
    )
    parser.add_argument(
        "--sim-frame-dist",
        type=float,
        default=2_000_000.0,
        help="KNN similarity threshold for exploration (default: 2000000)",
    )
    parser.add_argument(
        "--explore-weight",
        type=float,
        default=3.0,
        help="Exploration reward weight (default: 3.0)",
    )
    parser.add_argument(
        "--reward-scale",
        type=float,
        default=4.0,
        help="Overall reward scaling (default: 4.0)",
    )

    # Session/checkpoint
    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="Session name (default: auto-generated)",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to checkpoint to resume from"
    )

    # Device
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device: cuda or cpu (default: cuda)"
    )

    # Logging
    parser.add_argument(
        "--wandb", action="store_true", help="Enable Weights & Biases logging"
    )
    parser.add_argument(
        "--print-rewards",
        action="store_true",
        default=True,
        help="Print reward info during training",
    )

    args = parser.parse_args()

    # Session setup
    sess_id = args.session or str(uuid.uuid4())[:8]
    sess_path = Path(f"session_{sess_id}")
    sess_path.mkdir(exist_ok=True)

    print("\n" + "=" * 60)
    print("POKEMON BLUE RL TRAINING")
    print("=" * 60)
    print(f"Session: {sess_id}")
    print(f"ROM: {args.rom}")
    print(f"State: {args.state or 'None (starting from ROM)'}")
    print(f"Parallel envs: {args.num_cpu}")
    print(f"Episode length: {args.ep_length:,} steps")
    print(f"Device: {args.device}")
    print(f"Checkpoint: {args.checkpoint or 'None'}")
    print("=" * 60 + "\n")

    # Environment config
    env_config = {
        "rom_path": args.rom,
        "state_path": args.state,
        "headless": True,
        "max_steps": args.ep_length,
        "session_path": sess_path,
        "action_freq": args.action_freq,
        "obs_size": (36, 40),
        "use_grayscale": False,
        # KNN exploration (from PokemonRed)
        "use_screen_explore": True,
        "sim_frame_dist": args.sim_frame_dist,
        "explore_weight": args.explore_weight,
        "reward_scale": args.reward_scale,
        "frame_stacks": 3,
    }

    print("Environment config:")
    for k, v in env_config.items():
        print(f"  {k}: {v}")
    print()

    # Create vectorized environment
    print(f"Creating {args.num_cpu} parallel environments...")

    if args.num_cpu == 1:
        env = DummyVecEnv([make_env(0, env_config)])
    else:
        env = SubprocVecEnv([make_env(i, env_config) for i in range(args.num_cpu)])

    print("Environments created successfully!\n")

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=args.ep_length, save_path=str(sess_path), name_prefix="poke"
    )

    tensorboard_callback = TensorboardCallback(
        log_dir=str(sess_path),
        log_freq=1000,
    )

    callbacks = [checkpoint_callback, tensorboard_callback]

    # Weights & Biases logging
    if args.wandb:
        try:
            import wandb
            from wandb.integration.sb3 import WandbCallback

            run = wandb.init(
                project="pokemon-blue-rl",
                id=sess_id,
                config={
                    **env_config,
                    "num_cpu": args.num_cpu,
                    "batch_size": args.batch_size,
                    "n_epochs": args.n_epochs,
                    "gamma": args.gamma,
                    "learning_rate": args.learning_rate,
                },
                sync_tensorboard=True,
                monitor_gym=True,
                save_code=True,
            )
            callbacks.append(WandbCallback())
            print("W&B logging enabled\n")
        except ImportError:
            print("Warning: wandb not installed, skipping W&B logging\n")

    # Create or load model
    n_steps = args.ep_length // 8  # Steps per rollout (like PokemonRed)

    if args.checkpoint and exists(args.checkpoint):
        print(f"Loading checkpoint: {args.checkpoint}")
        model = PPO.load(args.checkpoint, env=env, device=args.device)
        # Update rollout buffer sizes
        model.n_steps = n_steps
        model.n_envs = args.num_cpu
        model.rollout_buffer.buffer_size = n_steps
        model.rollout_buffer.n_envs = args.num_cpu
        model.rollout_buffer.reset()
        print("Checkpoint loaded!\n")
    else:
        print("Creating new PPO model...")
        model = PPO(
            "CnnPolicy",
            env,
            verbose=1,
            n_steps=n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            learning_rate=args.learning_rate,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            tensorboard_log=str(sess_path),
            device=args.device,
        )
        print("Model created!\n")

    # Calculate total timesteps
    total_timesteps = args.ep_length * args.num_cpu * args.total_episodes

    print(f"Starting training...")
    print(f"  Total timesteps: {total_timesteps:,}")
    print(f"  Episodes: {args.total_episodes:,}")
    print(f"  Steps per episode: {args.ep_length:,}")
    print(f"  N steps (rollout): {n_steps:,}")
    print(f"  Batch size: {args.batch_size}")
    print()
    print("Monitor progress with TensorBoard:")
    print(f"  tensorboard --logdir {sess_path}")
    print()

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=CallbackList(callbacks),
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
    finally:
        # Save final model
        final_path = sess_path / "final_model"
        model.save(str(final_path))
        print(f"\nSaved final model to: {final_path}.zip")

        # Close environments
        env.close()

        if args.wandb:
            try:
                run.finish()
            except:
                pass

    print("\nTraining complete!")
    print(f"Session: {sess_path}")
    print(f"Checkpoints saved in: {sess_path}")


if __name__ == "__main__":
    main()
