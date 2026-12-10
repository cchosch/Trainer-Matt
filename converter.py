"""Turn human replays into (game state, human move) pairs for imitation training.

A replay only lists what was played, when and where. The states are rebuilt by running the
simulator and feeding it both players' moves at the recorded ticks. The original shuffle is not
in the data, so each deck's starting order is worked out from the order its cards were played.

    python converter.py hog_eq_replays.parquet il_dataset.npz
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import royalesim as rs

from agent import affordable, xy_to_tile
from encode import MAX_UNITS, encode
from sim import (ABILITY, ABILITY_SLOT, ARENA_H, ARENA_W, DEPLOY_REASONS, DRAW, HAND_SIZE, NAME_TO_ID,
                 NOOP, OK, State, T, get_state, make_battle, new_game)

Payload = dict[str, Any]

TOWER_TROOPS: dict[str, str] = {  # replay tower card -> simulator unit type
    "tower-princess": "PrincessTower",
    "cannoneer": "Cannoneer",
    "dagger-duchess": "DaggerDuchess",
    "royal-chef": "ChefTower",
}
FORM: dict[str | None, int] = {"ev1": 1, "hero": 2}
EXCEPTIONS: dict[str, str] = {
    "the-log": "Log", "x-bow": "Xbow", "archers": "Archer",
    "ice-spirit": "IceSpirits", "fire-spirit": "FireSpirits",
    "furnace": "FirespiritHut", "dart-goblin": "BlowdartGoblin",
    "executioner": "AxeMan", "bandit": "Assassin", "wall-breakers": "Wallbreakers",
    "ice-golem": "IceGolemite", "sparky": "ZapMachine", "lumberjack": "RageBarbarian",
    "night-witch": "DarkWitch", "royal-ghost": "Ghost", "magic-archer": "EliteArcher",
    "elixir-collector": "Elixir Collector", "mother-witch": "WitchMother",
    "barbarian-barrel": "BarbLog", "cannon-cart": "MovingCannon",
    "flying-machine": "DartBarrell", "zappies": "MiniSparkys",
    "elite-barbarians": "AngryBarbarians", "guards": "SkeletonWarriors",
    "skeleton-barrel": "SkeletonBalloon", "giant-snowball": "Snowball",
    "void": "DarkMagic", "rune-giant": "GiantBuffer",
    "heal-spirit": "Heal", "spirit-empress": "MergeMaiden",
}
SIDES = ("team", "opponent")  # replay side -> simulator team 0 / 1
REPLAY_UNITS_PER_TILE = 1000
NOT_ENOUGH_ELIXIR = DEPLOY_REASONS.index("NOT_ENOUGH_ELIXIR")
N_ABILITY_BUTTONS: int = rs.ABILITY_BUTTONS
PLAY_DELAY = 20  # ticks (1 second) between tapping a card and it landing in the real game


def card_map(card_key: str) -> tuple[int, int]:
    """Replay card key -> (simulator card id, form); form 0 = normal, 1 = evolution, 2 = hero."""
    m = re.match(r"^(.*?)(?:-(ev\d+|hero))?$", card_key)
    assert m is not None
    base, suffix = m.group(1), m.group(2)
    name = EXCEPTIONS.get(base) or "".join(w.capitalize() for w in base.split("-"))
    if name not in NAME_TO_ID:
        raise KeyError(f"no simulator card for replay card {card_key!r} (tried {name!r})")
    return NAME_TO_ID[name], FORM.get(suffix, 0)


def tower_map(tower_card: dict[str, Any]) -> tuple[str, int]:
    """Replay tower card -> (simulator unit type, level)."""
    return TOWER_TROOPS[tower_card["card_key"]], int(tower_card["level"])


def event_xy(event: dict[str, Any]) -> tuple[int, int]:
    """Where a replay play landed, in simulator units (team 0 at low y)."""
    c = event["coordinates"]["native_world_units"]
    scale = T // REPLAY_UNITS_PER_TILE
    return (min(max(int(c["x"]) * scale, 0), ARENA_W - 1),
            min(max(int(c["y"]) * scale, 0), ARENA_H - 1))


def infer_deck_order(deck: list[int], plays: list[int]) -> tuple[list[int], int]:
    """Order `deck` so that an unshuffled game deals hands matching the order cards were played.

    The simulator deals the first four cards as the opening hand and cycles the rest in order;
    a played card goes to the back of the queue. Returns (ordered deck, number of leading plays
    the order explains). The count equals len(plays) when the whole game is consistent.
    """
    n = len(deck)
    # positions 0-3 are the opening hand, 4-7 the queue; `slots[p]` is the card at position p
    best: tuple[int, list[int | None]] = (-1, [None] * n)
    budget = 20000

    def search(i: int, hand: list[int], queue: list[int], slots: list[int | None]) -> bool:
        nonlocal best, budget
        if i > best[0]:
            best = (i, slots.copy())
        if i == len(plays):
            return True
        budget -= 1
        if budget < 0:
            return False
        card = plays[i]
        if card in slots:
            options = [p for p in hand if slots[p] == card]
        else:
            unknown = [p for p in hand if slots[p] is None]
            # unassigned opening-hand positions are interchangeable: try only the first
            opening = [p for p in unknown if p < HAND_SIZE][:1]
            options = opening + [p for p in unknown if p >= HAND_SIZE]
        for p in options:
            was = slots[p]
            slots[p] = card
            new_hand = [queue[0] if h == p else h for h in hand]
            if search(i + 1, new_hand, queue[1:] + [p], slots):
                return True
            slots[p] = was
        return False

    search(0, list(range(HAND_SIZE)), list(range(HAND_SIZE, n)), [None] * n)
    explained, slots = best
    rest = [c for c in deck if c not in slots]
    return [c if c is not None else rest.pop(0) for c in slots], explained


@dataclass
class Samples:
    """Training rows from one or more games, one row per decision."""
    glob: list[np.ndarray] = field(default_factory=list)
    units: list[np.ndarray] = field(default_factory=list)
    unit_ids: list[np.ndarray] = field(default_factory=list)
    hand_ids: list[np.ndarray] = field(default_factory=list)
    next_id: list[int] = field(default_factory=list)
    card_mask: list[np.ndarray] = field(default_factory=list)
    slot: list[int] = field(default_factory=list)   # 0-3 hand slot, NOOP or ABILITY
    tile: list[int] = field(default_factory=list)   # own-view tile, -1 when no card was played
    game: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.slot)

    def add(self, team: int, s: State, mask: np.ndarray, slot: int, tile: int, game: int) -> None:
        g, u, uid, hid, nid = encode(team, s)
        self.glob.append(g)
        self.units.append(u.astype(np.float16))
        self.unit_ids.append(uid.astype(np.int16))
        self.hand_ids.append(hid.astype(np.int16))
        self.next_id.append(int(nid))
        self.card_mask.append(mask)
        self.slot.append(slot)
        self.tile.append(tile)
        self.game.append(game)

    def extend(self, other: Samples) -> None:
        for name in self.__dataclass_fields__:
            getattr(self, name).extend(getattr(other, name))

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            'glob': np.array(self.glob, dtype=np.float32).reshape(-1, 9),
            'units': np.array(self.units, dtype=np.float16).reshape(-1, MAX_UNITS, 5),
            'unit_ids': np.array(self.unit_ids, dtype=np.int16).reshape(-1, MAX_UNITS),
            'hand_ids': np.array(self.hand_ids, dtype=np.int16).reshape(-1, HAND_SIZE),
            'next_id': np.array(self.next_id, dtype=np.int16),
            'card_mask': np.array(self.card_mask, dtype=bool).reshape(-1, HAND_SIZE + 2),
            'slot': np.array(self.slot, dtype=np.int8),
            'tile': np.array(self.tile, dtype=np.int16),
            'game': np.array(self.game, dtype=np.int32),
        }


@dataclass
class ReplayResult:
    samples: Samples
    outcomes: Counter  # how each replay move fared in the simulator ('OK', 'NOT_IN_HAND', ...)
    winner: int        # simulator's result: 0 / 1, 2 for a draw, -1 if the replay ended first
    expected_winner: int  # the real game's result in the same coding

    @property
    def accepted(self) -> float:
        """Share of the moves made while the simulated game was still running that it accepted."""
        total = sum(self.outcomes.values()) - self.outcomes['AFTER_GAME_OVER']
        return self.outcomes['OK'] / total if total else 0.0

    @property
    def ended_early(self) -> bool:
        """The simulated game finished before the real one did."""
        return self.outcomes['AFTER_GAME_OVER'] > 0


def _levels(deck_cards: list[dict[str, Any]], order: list[int], ids: list[int]) -> list[int]:
    by_id = {i: int(c["level"]) for i, c in zip(ids, deck_cards)}
    return [by_id[i] for i in order]


_FORM_OK: dict[tuple[int, int], bool] = {}


def _supported_forms(b: rs.Battle, deck: list[int], forms: list[int]) -> list[int]:
    """Replace evolution / hero forms the simulator cannot load with the plain card."""
    out = []
    for k, (card, form) in enumerate(zip(deck, forms)):
        if form and (card, form) not in _FORM_OK:
            alone = [form if j == k else 0 for j in range(len(deck))]
            try:
                new_game(b, [deck, deck], shuffle=0, forms=[alone, []])
                _FORM_OK[card, form] = True
            except ValueError:
                _FORM_OK[card, form] = False
        out.append(form if form and _FORM_OK[card, form] else 0)
    return out


def _card_mask(s: State, team: int, b: rs.Battle) -> np.ndarray:
    """[6] choices open to the player, by elixir only (tile rules are left to the simulator)."""
    ability = b.check_deploy(team, ABILITY_SLOT, 0, 0) == OK
    return np.append(affordable(s['players'][team]), [True, ability])


def replay_game(payload: Payload, learn_sides: Iterable[str] = SIDES, b: rs.Battle | None = None,
                noop_every: int = 20, max_wait: int = 20, play_delay: int = PLAY_DELAY,
                game: int = 0) -> ReplayResult:
    """Re-run one replay in the simulator and collect training rows for `learn_sides`.

    noop_every: also record a "wait" row every this many ticks while the player could afford a
                card and did not play within the next `noop_every` ticks (0 turns this off).
    max_wait:   if the simulator's elixir runs slightly behind the real game, wait up to this
                many ticks for a move to become affordable before giving up on it.
    play_delay: ticks between the recorded tap and the card landing. The training row is the
                state at the tap (what the player saw); the simulator plays the card after the delay.
    """
    b = b or make_battle()
    battle = payload["battle"]
    events = sorted(payload["events"], key=lambda e: (e["replay_tick_20hz"], e["source_index"]))
    learn = {SIDES.index(side) for side in learn_sides}

    decks, forms, levels, tower_levels = [], [], [], []
    for team, side in enumerate(SIDES):
        player = battle[side]["players"][0]
        mapped = [card_map(c["card_key"]) for c in player["deck"]]
        ids = [m[0] for m in mapped]
        form_of = dict(mapped)
        plays = [card_map(e["card_key"])[0] for e in events
                 if e["kind"] == "play_card" and e["side"] == side]
        order, _ = infer_deck_order(ids, [p for p in plays if p in form_of])
        decks.append(order)
        forms.append([form_of[i] for i in order])
        levels.append(_levels(player["deck"], order, ids))
        tower_levels.append(tower_map(player["tower_card"])[1])
    forms = [_supported_forms(b, deck, f) for deck, f in zip(decks, forms)]
    try:
        new_game(b, decks, shuffle=0, forms=forms, levels=levels, tower_levels=tower_levels)
    except ValueError:  # a level the simulator's tables lack: fall back to its default levels
        new_game(b, decks, shuffle=0, forms=forms)

    samples = Samples()
    outcomes: Counter = Counter()
    play_ticks = {team: [e["replay_tick_20hz"] for e in events if e["side"] == SIDES[team]]
                  for team in learn}

    def advance(target: int) -> State:
        """Run the simulator up to `target`, recording "wait" rows on the way."""
        s = get_state(b)
        while s['tick'] < target and not s['game_over']:
            nxt = target
            if noop_every:
                nxt = min(target, (s['tick'] // noop_every + 1) * noop_every)
            b.step([], nxt - s['tick'])
            s = get_state(b)
            if not noop_every or s['tick'] % noop_every or s['game_over']:
                continue
            for team in learn:
                if any(s['tick'] <= t < s['tick'] + noop_every for t in play_ticks[team]):
                    continue  # a move is about to happen: this is not a "wait" moment
                mask = _card_mask(s, team, b)
                if mask[:HAND_SIZE].any() or mask[ABILITY]:
                    samples.add(team, s, mask, NOOP, -1, game)
        return s

    # each move appears twice on the timeline: when it was tapped (the state the player saw,
    # kept for the training row) and when it lands in the simulator
    TAP, LAND = 0, 1
    timeline = [(e["replay_tick_20hz"], TAP, k) for k, e in enumerate(events)
                if SIDES.index(e["side"]) in learn]
    timeline += [(e["replay_tick_20hz"] + play_delay, LAND, k) for k, e in enumerate(events)]
    seen: dict[int, tuple[State, np.ndarray]] = {}

    for tick, phase, k in sorted(timeline):
        e = events[k]
        team = SIDES.index(e["side"])
        s = advance(tick)
        if s['game_over']:
            outcomes['AFTER_GAME_OVER'] += phase == LAND
            continue
        if phase == TAP:
            seen[k] = (s, _card_mask(s, team, b))
            continue

        if e["kind"] == "activate_ability":
            button = next((j for j in range(N_ABILITY_BUTTONS)
                           if b.check_deploy(team, HAND_SIZE + j, 0, 0) == OK), None)
            if button is None:
                outcomes['ABILITY_REFUSED'] += 1
                continue
            if k in seen and button == 0 and seen[k][1][ABILITY]:
                samples.add(team, *seen[k], ABILITY, -1, game)
            b.step([(team, HAND_SIZE + button, 0, 0)], 0)
            outcomes['OK'] += 1
            continue

        card, _ = card_map(e["card_key"])
        hand = s['players'][team]['hand']
        if card not in hand:
            outcomes['NOT_IN_HAND'] += 1
            continue
        slot = hand.index(card)
        x, y = event_xy(e)
        reason = b.check_deploy(team, slot, x, y)
        waited = 0
        while reason == NOT_ENOUGH_ELIXIR and waited < max_wait:
            b.step([], 1)
            waited += 1
            reason = b.check_deploy(team, slot, x, y)
        if reason != OK:
            outcomes[DEPLOY_REASONS[reason]] += 1
            continue
        if k in seen:
            tap_state, tap_mask = seen[k]
            tap_hand = tap_state['players'][team]['hand']
            # only learn from the move if the player could really have made it in the state shown
            if card in tap_hand and tap_mask[tap_hand.index(card)]:
                samples.add(team, tap_state, tap_mask, tap_hand.index(card),
                            xy_to_tile(x, y, team), game)
        b.step([(team, slot, x, y)], 0)
        outcomes['OK'] += 1

    final = get_state(b)
    expected = {"victory": 0, "defeat": 1}.get(battle.get("result"), DRAW)
    return ReplayResult(samples, outcomes, final['winner'], expected)


def hog_sides(payload: Payload) -> list[str]:
    """Which players of a replay run the Hog-Earthquake deck (same rule as peek.py)."""
    from peek import is_hog_deck
    return [side for side in SIDES
            if is_hog_deck(c["card_key"] for c in payload["battle"][side]["players"][0]["deck"])]


def convert(parquet_path: str, out_path: str, limit: int | None = None, noop_every: int = 20,
            min_accepted: float = 0.9) -> dict[str, Any]:
    """Convert a parquet file of replays into one .npz training set; returns summary numbers.

    Games where fewer than `min_accepted` of the moves could be reproduced are dropped: their
    simulated states have drifted too far from the real game to learn from.
    """
    import pandas as pd

    payloads = pd.read_parquet(parquet_path, columns=["payload_json"])["payload_json"]
    if limit:
        payloads = payloads[:limit]
    b = make_battle()
    data = Samples()
    outcomes: Counter = Counter()
    stats = {'games': 0, 'kept': 0, 'failed': 0, 'ended_early': 0, 'winner_known': 0, 'winner_match': 0}
    for game, text in enumerate(payloads):
        payload = json.loads(text)
        stats['games'] += 1
        try:
            res = replay_game(payload, hog_sides(payload), b, noop_every=noop_every, game=game)
        except (KeyError, ValueError) as err:
            stats['failed'] += 1
            outcomes[f'FAILED: {type(err).__name__}'] += 1
            continue
        outcomes.update(res.outcomes)
        if res.accepted < min_accepted:
            continue
        stats['kept'] += 1
        stats['ended_early'] += res.ended_early
        if res.winner in (0, 1) and res.expected_winner in (0, 1):
            stats['winner_known'] += 1
            stats['winner_match'] += res.winner == res.expected_winner
        data.extend(res.samples)
        if stats['games'] % 500 == 0:
            print(f"{stats['games']} games, {len(data)} rows", flush=True)
    arrays: dict[str, Any] = data.arrays()
    np.savez_compressed(out_path, **arrays)
    slots = Counter(data.slot)
    return {**stats, 'rows': len(data), 'card_rows': sum(v for k, v in slots.items() if k < HAND_SIZE),
            'wait_rows': slots[NOOP], 'ability_rows': slots[ABILITY], 'move_outcomes': dict(outcomes)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("parquet", nargs="?", default="hog_eq_replays.parquet")
    ap.add_argument("out", nargs="?", default="il_dataset.npz")
    ap.add_argument("--limit", type=int, help="only convert the first N games")
    ap.add_argument("--noop-every", type=int, default=20, help='ticks between "wait" rows (0 = none)')
    ap.add_argument("--min-accepted", type=float, default=0.9,
                    help="drop games where fewer than this share of moves could be replayed")
    args = ap.parse_args()
    summary = convert(args.parquet, args.out, args.limit, args.noop_every, args.min_accepted)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
