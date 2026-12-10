import royalesim as rs
import json

OV = {"cards.CARD_TABLE": json.dumps("client160635007_20261103")}
def make_battle():
    return rs.Battle(None, [[0, 1, 2], [0, 1, 2]], calibration_overrides=OV)
