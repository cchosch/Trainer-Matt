import json, re
from datasets import load_dataset

base = "hf://datasets/A1A2CV3/IL_Replay_1115/"
replays = load_dataset("parquet", data_files=base + "replays/*.parquet", split="train")

HOG_EQ = {"hog-rider", "earthquake", "cannon", "firecracker",
          "mighty-miner", "skeletons", "electro-spirit", "the-log"}

def base_key(k):
    return re.sub(r"-(ev\d+|hero)$", "", k)

def hog_sides(row):
    p = json.loads(row["payload_json"])
    sides = []
    for side in ("team", "opponent"):
        deck = {base_key(c["card_key"]) for c in p["battle"][side]["players"][0]["deck"]}
        if {"hog-rider", "earthquake"} <= deck and len(deck & HOG_EQ) >= 6:
            sides.append(side)
    return {"hog_sides": sides}

replays = replays.map(hog_sides, num_proc=4)            # adds a column; 4 = CPU cores used
hog = replays.filter(lambda r: len(r["hog_sides"]) > 0)

print(len(hog), "games")
hog.to_parquet("hog_eq_replays.parquet")