"""Generate a tiny synthetic NLG dataset in LAMOL/SQuAD format for a SAFM smoke test.

This only checks that the pipeline runs end to end; scores on it mean nothing.
Usage: python make_smoke_data.py <out_dir>
"""
import json
import os
import random
import sys

random.seed(0)
NAMES = ["Green Man", "Blue Spice", "The Eagle", "Zizzi", "Aromi", "Cotto", "The Mill", "Alimentum"]
FOODS = ["Italian", "French", "Chinese", "Japanese", "English", "Indian"]
AREAS = ["riverside", "city centre"]
HOTEL_NAMES = ["Hotel Nikko", "Grand Hyatt", "Marriott Union", "Inn at Union", "Phoenix Hotel"]


def e2e_example(i):
    n, f, a = random.choice(NAMES), random.choice(FOODS), random.choice(AREAS)
    ctx = f"name[{n}], food[{f}], area[{a}]"
    ans = f"{n} serves {f} food in the {a} area."
    return ctx, ans


def rest_example(i):
    n, f = random.choice(NAMES), random.choice(FOODS)
    ctx = f"inform(name='{n}';food='{f.lower()}')"
    ans = f"{n} is a nice restaurant that serves {f.lower()} food."
    return ctx, ans


def to_squad(examples, task):
    data = []
    for i, (ctx, ans) in enumerate(examples):
        data.append({
            "title": "",
            "paragraphs": [{
                "context": ctx,
                "qas": [{
                    "id": f"{task}-{i}",
                    "answers": [{"answer_start": None, "text": ans}],
                    "question": "what is the natural language form ?",
                    "is_impossible": False,
                }],
            }],
        })
    return {"data": data}


def main(out_dir, n_train=48, n_test=16):
    os.makedirs(out_dir, exist_ok=True)
    for task, gen in [("e2enlg", e2e_example), ("rnnlg.rest", rest_example)]:
        for split, n in [("train", n_train), ("test", n_test)]:
            path = os.path.join(out_dir, f"{task}_to_squad-{split}-v2.0.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(to_squad([gen(i) for i in range(n)], task), f)
            print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
