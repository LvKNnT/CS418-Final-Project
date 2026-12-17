"""Build SGD NLG task files for the SAFM code (e.g. SGD.hotel.nlg) from the raw Schema-Guided Dialogue data.

The SAFM authors did not release these files. Their names (SGD-['sgd_hotels']-NLG-{train,dev,test}.json) and sizes
(SAFM/SAFM/data_attrs.json) come from the ToDCL benchmark (Madotto et al., 2021), so this script re-implements
ToDCL's steps (data/SGD.py, utils/preprocess.py, utils/dataloader.py:get_NLG_from_dial) without its dependencies:
  1. read every SGD dialogue (train+dev+test), build per-turn system-act strings, e.g.
     INFORM(phone_number="...") OFFER(hotel_name="...")  from acts in INFORM/CONFIRM/OFFER/NOTIFY_*/INFORM_COUNT;
  2. keep single-service dialogues, group by service (Hotels_1..4 -> sgd_hotels), and split each service's
     dialogues 70/10/20 in file order;
  3. drop dev/test dialogues using an intent that never occurs in train;
  4. one NLG example per non-first, non-empty system turn: input = latest act string, output = system utterance;
  5. write LAMOL/SQuAD-style JSON (the format of the L2KD files the SAFM code reads).

Usage (project root):  .conda-safm/python.exe -I runs/make_sgd_nlg.py data/sources/dstc8-schema-guided-dialogue data/l2kd_data/nlg_data [domain ...]
Default domain: sgd_hotels.
"""
import glob, json, os, re, sys
from collections import defaultdict

ALLOWED = ["INFORM", "CONFIRM", "OFFER", "NOTIFY_SUCCESS", "NOTIFY_FAILURE", "INFORM_COUNT"]
DUP = "dlg-ff2b8de2-467d-4917-be13-1529765752e9"   # ToDCL skips this duplicated dialogue


def norm(s):  # ToDCL remove_numbers_from_string
    for n in re.findall(r"_\d+", s):
        s = s.replace(n, "")
    s = s.lower()
    return {"hotels": "hotel", "restaurants": "restaurant", "flights": "flight", "movies": "movie"}.get(s, s)


def read_split(root, split):
    data = []
    for f in sorted(glob.glob(os.path.join(root, split, "*.json"))):
        if "schema.json" in f:
            continue
        for d in json.load(open(f, encoding="utf-8")):
            turns = []
            for t_idx, t in enumerate(d["turns"]):
                if t["speaker"] == "USER":
                    turns.append({"spk": "USER", "utt": t["utterance"]})
                    api = defaultdict(dict)
                    for fr in t["frames"]:
                        if fr["state"]["active_intent"] != "NONE":
                            for k, v in fr["state"]["slot_values"].items():
                                api[fr["state"]["active_intent"]][k] = v[0]
                    for fr in t["frames"]:
                        for slot in fr["state"]["requested_slots"]:
                            api[fr["state"]["active_intent"]][slot] = "?"
                    intents = set(norm(i) for i, slots in api.items() if any(s != "none" for s in slots))
                    turns.append({"spk": "API", "service": sorted(intents)})
                else:
                    groups = defaultdict(list)
                    for a in t["frames"][0]["actions"]:
                        if a["act"] in ALLOWED:
                            groups[a["act"]].append([a["slot"], a["values"]])
                    s = ""
                    for k, v in groups.items():
                        s += f"{k}("
                        for arg, val in v:
                            if len(val) > 0:
                                s += f'{arg}="{val[0].replace(chr(34), chr(39))}",'
                        if s[-1] == ",":
                            s = s[:-1]
                        s += ") "
                    turns.append({"spk": "API-OUT", "utt": s})
                    turns.append({"spk": "SYSTEM", "utt": t["utterance"], "turn_id": t_idx})
            data.append({"id": d["dialogue_id"], "services": ["SGD_" + s for s in d["services"]], "dialogue": turns})
    return data


def split_by_service(data):
    by = defaultdict(list)
    for dial in data:
        if len(dial["services"]) == 1:
            by[str(sorted(dial["services"]))].append(dial)
    out = defaultdict(lambda: ([], [], []))
    for dom, dials in by.items():
        n = len(dials)
        a, b = int(n * 0.7), int(n * 0.8)          # np.split(data, [0.7n, 0.8n])
        name = str(sorted(norm(s) for s in eval(dom)))
        for i, part in enumerate((dials[:a], dials[a:b], dials[b:])):
            out[name][i].extend(part)
    return out


def nlg_examples(dials):
    ex = []
    for dial in dials:
        if dial["id"] == DUP:
            continue
        latest = "API-OUT: "
        for idx_t, t in enumerate(dial["dialogue"]):
            if t["spk"] == "API-OUT":
                latest = t["utt"].strip()
            elif t["spk"] == "SYSTEM" and idx_t != 0 and t["utt"] != "":
                if latest != "":
                    ex.append((dial["id"], t["turn_id"], latest, t["utt"].strip()))
                latest = ""
    return ex


def main():
    root, out_dir = sys.argv[1], sys.argv[2]
    domains = sys.argv[3:] or ["sgd_hotels"]
    data = read_split(root, "train") + read_split(root, "dev") + read_split(root, "test")
    splits = split_by_service(data)
    train_intents = {s for tr, _, _ in splits.values() for d in tr for t in d["dialogue"] if t["spk"] == "API" for s in t["service"]}

    def keep(dials):  # ToDCL filter_services: drop dialogues with an intent unseen in train
        return [d for d in dials if all(s in train_intents for t in d["dialogue"] if t["spk"] == "API" for s in t["service"])]

    os.makedirs(out_dir, exist_ok=True)
    for dom in domains:
        key = str([dom])
        tr, dv, te = splits[key]
        for split, dials in (("train", tr), ("dev", keep(dv)), ("test", keep(te))):
            ex = nlg_examples(dials)
            js = {"data": [{"title": "", "paragraphs": [{"context": ctx, "qas": [{
                "id": f"SGD-{key}-{did}-{tid}-SYSTEM", "question": "what is the natural language form ?",
                "answers": [{"answer_start": None, "text": utt}], "is_impossible": False}]}]}
                for did, tid, ctx, utt in ex]}
            path = os.path.join(out_dir, f"SGD-{key}-NLG-{split}.json")
            json.dump(js, open(path, "w", encoding="utf-8"))
            print(f"{dom} {split}: {len(dials)} dialogues, {len(ex)} examples -> {path}")


if __name__ == "__main__":
    main()
