import royalesim as rs
import json 
import random
from encode import encode 
import numpy as np

b = rs.Battle(card_names=None, slot_of_k=[[0,1,2], [0,1,2]])
ids = {row[0]: i for i, row in enumerate(json.loads(b.catalogue_json()))}

def random_action(b, team, rng):
    if rng.random() > .9:
        slot = rng.randrange(4)
        tile_x = rng.randrange(18) * 18000 + 9000
        tile_y = rng.randrange(32) * 18000 + 9000
        if b.check_deploy(team, slot, tile_x, tile_y) == 0:
            return (team, slot, tile_x, tile_y)
    return None

def play_game(seed):
    deck = [0, 1, 2, 3, 4, 5, 6, 7]
    rng = random.Random(seed)
    b.reset(seed=seed, decks=[deck, deck], shuffle=1, start_tick=0, elixir_milli=[5000,5000], tower_hp=None, spawns=[])
    s = json.loads(b.state_json())

    while s["game_over"] != True:
        blue = random_action(b, 0, rng)
        red = random_action(b, 1, rng)
        cmds = []
        if blue: cmds.append(blue)
        if red: cmds.append(red)
        b.step(cmds, 20)
        s = json.loads(b.state_json())
        print(encode(1, s))
    return s["winner"]

play_game(0)


    