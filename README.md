# Pokemon Blue RL Training

Train reinforcement learning agents to play Pokemon Blue using PPO with Stable-Baselines3.

## Features

- **Gymnasium Environment**: Full Pokemon Blue environment with KNN-based exploration reward
- **PPO Training**: Uses Stable-Baselines3's PPO with parallel environments
- **Frame Stacking**: 3-frame stacking with visual memory strips
- **TensorBoard Logging**: Track training progress with detailed metrics
- **Simple Scripts**: Clean training and manual play scripts

## Project Structure

```
pokemon_blue_rl/
├── envs/
│   ├── pokemon_blue_env.py    # Gymnasium environment wrapper
│   ├── memory_addresses.py    # Game Boy memory addresses  
│   ├── reward_calculator.py   # Reward shaping
│   ├── global_map.py          # Map coordinate mapping
│   └── events.json            # Event flags for progression
├── training/
│   └── tensorboard_callback.py # TensorBoard logging
├── assets/
│   ├── map_data.json          # Basic map data
│   └── map_data_full.json     # Full 226 regions
├── states/                    # Save states
├── sessions/                  # Training output
├── train_blue.py              # Main training script
├── play_pokemon.py            # Manual play for creating states
└── requirements.txt           # Dependencies
```

## Requirements

- Python 3.10+
- Pokemon Blue ROM (`PokemonBlue.gb`)
- NVIDIA GPU with CUDA (recommended)

## Quick Start

### 1. Install Dependencies

```bash
cd pokemon_blue_rl
pip install -r requirements.txt
```

### 2. Add Your ROM

Place your Pokemon Blue ROM in the project directory as `PokemonBlue.gb`.

### 3. Create a Save State (Optional but Recommended)

Play the game manually to skip the intro and get your starter:

```bash
python play_pokemon.py
```

Controls in game window:
- Arrow Keys: Move
- Z: A button
- X: B button
- Enter: Start
- S: Save state

Play until you have your starter Pokemon, then press S to save.

### 4. Start Training

```bash
# With save state (recommended - much faster!)
python train_blue.py --state states/has_starter.state

# From ROM start
python train_blue.py

# With GPU
python train_blue.py --state states/has_starter.state --device cuda

# With more parallel environments
python train_blue.py --state states/has_starter.state --num-cpu 32
```

## Training Options

| Argument | Description | Default |
|----------|-------------|---------|
| `--rom` | Path to ROM | `PokemonBlue.gb` |
| `--state` | Initial save state | None |
| `--num-cpu` | Parallel environments | 16 |
| `--ep-length` | Steps per episode | 20480 |
| `--total-episodes` | Total episodes | 5000 |
| `--batch-size` | PPO batch size | 128 |
| `--device` | cuda or cpu | cuda |
| `--checkpoint` | Resume from checkpoint | None |
| `--session` | Session name | Auto |

## Monitoring Training

### TensorBoard

```bash
tensorboard --logdir session_XXXXXXXX
```

Open `http://localhost:6006` in browser.

### Checkpoints

Checkpoints are saved automatically in your session folder:
- `session_XXXXXXXX/poke_NNNN_steps.zip` - Periodic checkpoints
- `session_XXXXXXXX/final_model.zip` - Final model

## How It Works

### Environment

The environment wraps PyBoy emulator and provides:
- Downscaled RGB observations (36x40x3)
- 3-frame stacking with memory visualization strips
- 8 actions: up, down, left, right, A, B, start, select
- KNN-based exploration reward (rewards novel visual states)
- Event-based progression tracking

### Reward Shaping

| Component | Description |
|-----------|-------------|
| Exploration | KNN distance from seen frames |
| Leveling | Pokemon level increases |
| Badges | Major bonus for gym badges |
| Events | Story progression flags |
| HP | Health management |
| Deaths | Penalty for fainting |

### PPO Hyperparameters (from PokemonRed)

- Learning rate: 2.5e-4
- Gamma (discount): 0.998
- N epochs: 3
- Batch size: 128
- GAE lambda: 0.95
- Clip range: 0.2

## Tips

1. **Use a save state** - Skips 10-15 min intro per reset
2. **Use GPU** - 10-50x faster than CPU
3. **More environments** - 16-32 parallel envs for good GPU utilization
4. **Monitor TensorBoard** - Watch exploration and level metrics
5. **Train long** - May need 10M+ steps to see gym progress

## References

- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [PyBoy](https://github.com/Baekalfen/PyBoy)
- [Gymnasium](https://gymnasium.farama.org/)
