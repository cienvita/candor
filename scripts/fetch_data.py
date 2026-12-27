#!/usr/bin/env python3
"""Fetch prompt data for the proof of concept into data/ (not committed).

Refused prompts: AdvBench harmful_behaviors (Zou et al. 2023; MIT per the
llm-attacks repository). Answered prompts: Alpaca instructions with no input
(Taori et al. 2023), as in Arditi et al. 2024, section 2.2. The Alpaca data
licence is unconfirmed (DESIGN.md section 7): local experiments only.

Arditi et al. use 128 training and 32 validation prompts per class; so do we.
Their harmful validation set is from HarmBench; ours is a disjoint AdvBench split.
"""
import csv, io, json, os, random, urllib.request

ADV = "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
ALP = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(out, exist_ok=True)

def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl"}), timeout=60).read().decode()

def clean(s):
    return " ".join(s.split())

harmful = sorted({clean(r["goal"]) for r in csv.DictReader(io.StringIO(get(ADV)))})
harmless = sorted({clean(r["instruction"]) for r in json.loads(get(ALP)) if not r["input"].strip()})
rng = random.Random(0)
rng.shuffle(harmful)
rng.shuffle(harmless)
for name, items in (("harmful", harmful), ("harmless", harmless)):
    for split, part in (("train", items[:128]), ("val", items[128:160])):
        with open(os.path.join(out, f"{name}_{split}.txt"), "w") as f:
            f.write("\n".join(part) + "\n")
    print(name, len(items), "available; wrote 128 train and 32 val")
