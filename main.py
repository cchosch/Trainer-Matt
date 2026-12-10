import royalesim as rs
import json 
import random
from encode import encode 
import numpy as np
from agent import act
from model import Policy
import time
from collections import Counter
from sim import make_battle

b = make_battle()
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




    



