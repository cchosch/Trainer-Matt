import royalesim as rs
import json 
import random
import numpy as np
import torch

F = {name: i for i, name in enumerate(rs.ENTITY_FIELDS)}
MAX_UNITS = 64
b = rs.Battle(card_names=None, slot_of_k=[[0,1,2], [0,1,2]])
ids = {row[0]: i for i, row in enumerate(json.loads(b.catalogue_json()))}

def encode(team, s):
    me = s['players'][team]
    op = s['players'][1 - team]

    my_elixir = me["elixir_milli"] / 10000
    time_elapsed = s['tick'] / 6000
    overtime = 1 if s['overtime'] else 0
    L, R = (1, 2) if team == 0 else (2,1)
    left_tower = me['tower_hp'][L] / me['tower_max_hp'][L]
    right_tower = me['tower_hp'][R] / me['tower_max_hp'][R]
    king_tower = me['tower_hp'][0] / me['tower_max_hp'][0]

    op_left_tower = op['tower_hp'][L] / op['tower_max_hp'][L]
    op_right_tower = op['tower_hp'][R] / op['tower_max_hp'][R]
    op_king_tower = op['tower_hp'][0] / op['tower_max_hp'][0]

    units = np.zeros((MAX_UNITS, 5), dtype=np.float32)
    unit_ids = np.zeros(MAX_UNITS, dtype=np.int64)
    
    e = 0
    for i in s['entities']:
        if i[F['kind']] in (2, 3):
            continue
        if e == MAX_UNITS: break

        x = i[F['x']] / 324000
        y = i[F['y']] / 576000
        if team == 1:
            x, y = 1-x, 1-y
        flying = 1 if i[F['flying']] else 0
        mine = 1 if i[F['team']] == team else 0
        hp_frac = i[F['hp']] / max(1, i[F['max_hp']])

        unit_ids[e] = i[F['unit_type']] + 1
        units[e] = [mine, x, y, hp_frac, flying]
        e += 1

    hand_ids = np.array([c+1 for c in me['hand']], dtype=np.int64)
    next_card_id = np.int64(me['next_card'] + 1)

    glob = np.array([my_elixir, time_elapsed, overtime, left_tower, right_tower, king_tower, op_left_tower, op_right_tower, op_king_tower], dtype=np.float32)

    return glob, units, unit_ids, hand_ids, next_card_id

def to_tensor(g):
    return torch.from_numpy(g).float().unsqueeze(0)

def to_tensor_ids(c):
    return torch.from_numpy(c).long().unsqueeze(0)