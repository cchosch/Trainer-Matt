#For converting replays from dataset 
import json, re
import royalesim as rs 
from main import make_battle

_b = make_battle()
CATALOGUE = json.loads(_b.catalogue_json())
NAME_TO_ID = {c[0]: i for i, c in enumerate(CATALOGUE)}

TOWER_TROOPS = {
    "tower-princess": None,
    "cannoneer": "Cannoneer",
    "dagger-duchess": "DaggerDuchess",
    "royal-chef": "ChefTower",
}
FORM = {"ev1": 1, "hero": 2}
EXCEPTIONS = {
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
}   

def card_map(card_key):
    
    m = re.match(r"^(.*?)(?:-(ev\d+|hero))?$", card_key)
    base, suffix = m.group(1), m.group(2)
    NAME = EXCEPTIONS.get(base) or "".join(w.capitalize() for w in base.split("-"))

    return NAME_TO_ID[name], FORM.get(suffix, 0) # 0 = normal, 1 = evo, 2 = hero

def tower_map(tower_card):
    return TOWER_TROOPS[tower_card['card_key'], tower_card["level"]]