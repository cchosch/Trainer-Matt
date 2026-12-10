import json
import torch
import royalesim as rs
from encode import encode, to_tensor, to_tensor_ids

ROWS, COLS = 32, 18
T = rs.SUBTILE

def sample(scores, illegal):
    scores = scores.masked_fill(illegal, -float('inf'))
    return torch.distributions.Categorical(logits=scores).sample().item()

def tile_to_xy(tile, team):
    row, col = divmod(tile, COLS)
    if team == 1:
         col, row = COLS - 1 - col, ROWS -1 -row
    return col * T + T // 2, row * T + T // 2

def act(policy, team, b):
    s = json.loads(b.state_json())
    me = s['players'][team]

    g, u, uid, hid, nid = encode(team, s)
    glob = to_tensor(g)
    units = to_tensor(u)
    unit_ids = to_tensor_ids(uid)
    hand_ids = to_tensor_ids(hid)
    next_card_id = torch.tensor([nid])

    with torch.no_grad():
        which, where = policy(glob, units, unit_ids, hand_ids, next_card_id)
    illegal = [cost * 1000 > me['elixir_milli'] for cost in me['hand_costs']] + [False]
    slot = sample(which, torch.tensor(illegal))
    if slot == 4:
        return None 
    
    bad = [b.check_deploy(team, slot, *tile_to_xy(t, team)) != 0 for t in range(ROWS * COLS)]
    if all(bad):
        return None
    tile = sample(where, torch.tensor(bad))
    x, y = tile_to_xy(tile, team)
    return (team, slot, x, y)