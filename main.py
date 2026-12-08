import royalesim as rs
import json 
import random
from encode import encode 
import numpy as np
from agent import act
from model import Policy
import time
from collections import Counter

b = rs.Battle(card_names=None, slot_of_k=[[0,1,2], [0,1,2]])
ids = {row[0]: i for i, row in enumerate(json.loads(b.catalogue_json()))}
card_names = ['HogRider', 'Earthquake', 'Cannon', 'Firecracker',
              'MightyMiner', 'Skeletons', 'ElectroSpirit', 'Log']

def random_action(b, team, rng):
    if rng.random() > .5:
        slot = rng.randrange(4)
        tile_x = rng.randrange(18) * 18000 + 9000
        tile_y = rng.randrange(32) * 18000 + 9000
        if b.check_deploy(team, slot, tile_x, tile_y) == 0:
            return (team, slot, tile_x, tile_y)
    return None



deck = [ids[n] for n in card_names]

policy = Policy()


wins = Counter()
rows = {0: Counter(), 1: Counter()}
cards = {0: Counter(), 1: Counter()}

for i in range(1000):
    b.reset(seed=i, decks=[deck, deck], shuffle=1, start_tick=0, elixir_milli=[5000,5000], tower_hp=None, spawns=[])
    while not json.loads(b.state_json())['game_over']:
        cmds = [c for c in (act(policy, 0, b), act(policy, 1, b)) if c is not None]
        result = b.step(cmds, 10)
        for cmd, r in zip(cmds, result):
            team = cmd[0]
            if r[1] == 0:
                cards[team][r[0]] += 1               # card_id
                rows[team][r[4] // rs.SUBTILE] += 1 
    wins[json.loads(b.state_json())['winner']] += 1

print(wins)

