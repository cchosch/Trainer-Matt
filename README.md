# Trainer-Matt

A Clash Royale bot that learns to play the Hog Rider + Earthquake deck in the
[`royalesim`](https://pypi.org/project/royalesim/) battle simulator: first by copying human
replays (imitation learning), then by playing games (reinforcement learning).

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest        # test suite
.venv/bin/python -m mypy          # type check
```

## Pipeline

```sh
python peek.py                                   # download replays, keep Hog-Earthquake games
python converter.py hog_eq_replays.parquet il_dataset.npz   # replays -> (state, move) rows
python train_il.py il_dataset.npz --out policy_il.pt        # copy the humans
python train_rl.py --init policy_il.pt --opponent self --out policy_rl.pt   # improve by playing
python evaluate.py --policy policy_rl.pt --opponent random --games 50
python main.py --policy policy_rl.pt             # watch one game's result
```

## Files

| File | What it does |
|---|---|
| `sim.py` | Simulator setup pinned to one card table; board geometry, deck and shared constants. |
| `encode.py` | Game state → network inputs, always from the player's own side of the board. |
| `model.py` | `Policy`: picks one of 6 choices (4 hand cards, wait, hero ability) and a tile per card. |
| `agent.py` | Legal-move masks, tile ↔ coordinate conversion, and move selection. |
| `env.py` | `RoyaleEnv`, a Gymnasium-style environment, plus random / idle / self-play opponents. |
| `peek.py` | Downloads the replay set and filters it to Hog-Earthquake decks. |
| `converter.py` | Re-runs replays in the simulator to rebuild the states humans acted on. |
| `train_il.py` | Behaviour cloning on the converted replays. |
| `train_rl.py` | REINFORCE against a random, idle or self-play opponent. |
| `evaluate.py` | Win rate of a checkpoint against an opponent. |
| `main.py` | Plays one game and prints the result. |

## The environment

```python
from env import RoyaleEnv, RandomOpponent

env = RoyaleEnv(opponent=RandomOpponent())
obs, info = env.reset(seed=0)
card_mask, tile_masks = env.action_masks()      # [6] and [4, 576], True = allowed
obs, reward, terminated, truncated, info = env.step((slot, tile))
```

- **Action**: `(slot, tile)`. Slots 0–3 are hand cards, 4 waits, 5 presses the hero ability.
  Tiles are `row * 18 + col` in the player's own view (own side at low rows).
- **Observation**: the tuple from `encode.encode`. It holds only what the player can see: own
  elixir and hand, both sides' towers, and every unit on the board.
- **Reward**: tower health removed from the enemy minus tower health lost (in towers), plus
  +1 / −1 for a win / loss. Weights are constructor arguments.
- A step is 10 simulator ticks (half a second) by default. A refused action becomes a wait and
  is named in `info["illegal"]`.

## How replays become training data

A replay lists only which card was played, when and where. `converter.py` rebuilds the board by
running both players' moves through the simulator:

- The original shuffle is not recorded, so each deck's starting order is worked out from the
  order its cards were played.
- A training row is the state at the moment the player tapped; the card lands 20 ticks later,
  matching the game's one-second play delay.
- "Wait" rows are sampled every 20 ticks when the player could afford a card and chose not to play.
- Games where fewer than 90% of the moves could be reproduced are dropped.

### Results so far

Converting the 6,488 filtered replays keeps 5,568 games and gives 1,142,391 rows (229,399 card
plays, 11,959 ability presses, 901,033 waits). The simulator accepts 97.4% of the human moves made
while its game is still running.

Four epochs of `train_il.py` on that set, then 100 games against the random player
(`evaluate.py --games 100 --seed 1000`):

| Policy | Wins | Crowns for / against |
|---|---|---|
| Untrained | 13 | 0.20 / 1.14 |
| Imitation (`policy_il.pt`) | 97 | 1.95 / 0.41 |

Moves are sampled from the policy. With `--greedy` a cloned policy almost never plays a card,
because waiting is the most likely choice at nearly every single moment. `train_rl.py` has only
been smoke-tested (a few updates); no RL result is claimed yet.

### Known limits

- In 2,543 of the kept games the simulated match ends before the real one, and where the
  simulator reaches a result it agrees with the real winner 64% of the time.

- Rebuilt states are approximations. The simulator and the real game drift apart over a match
  (tower troops other than the Tower Princess are not modelled, and exact timing is unknown), so
  late-game rows are less trustworthy than early ones.
- Evolved Mirror is not supported by the simulator and is played as plain Mirror.
- The opponent's hand and elixir are hidden from the policy, as in the real game.
