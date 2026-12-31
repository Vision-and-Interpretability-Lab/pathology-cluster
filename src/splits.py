"""New patient splits for the two image sets whose own splits leak. Writes splits/*.csv, moves nothing.

    python splits.py --panoptils data/.../PanopTILs --rings FOLDER_WITH_TRAIN_AND_TEST
"""
import argparse, csv, random
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--panoptils"); p.add_argument("--rings"); a = p.parse_args(); Path("splits").mkdir(exist_ok=True)


def write(name, rows):
    n, seen = {}, {}
    for g, s, _ in rows:
        n[s] = n.get(s, 0) + 1
        if seen.setdefault(g, s) != s: raise SystemExit(f"{g} is in two splits")
    with open(f"splits/{name}.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["group", "split", "file"]); w.writerows(rows)
    print(name, n, "groups", {s: len({g for g, t, _ in rows if t == s}) for s in n})


if a.panoptils:                    # all 118 hand-marked patients are also in the bigger part, so whole hospitals are kept aside instead
    files = {k: sorted(Path(a.panoptils).glob(f"{k}/*/**/rgbs/*.png")) for k in ("manual", "expanded")}
    who = lambda f: f.name[:12]; hand = {who(f) for f in files["manual"]}; every = hand | {who(f) for f in files["expanded"]}
    sites = sorted({x[5:7] for x in every}); random.Random(0).shuffle(sites); part, size = {}, {"test": 0, "validation": 0}
    for h in sites:
        k, m = sum(x[5:7] == h for x in hand), sum(x[5:7] == h for x in every)
        s = "test" if size["test"] + k <= .32 * len(hand) and k else "validation" if size["validation"] + m <= .12 * len(every) else "train"
        part[h] = s
        if s != "train": size[s] += k if s == "test" else m
    # test patients are judged on their hand-made marks only
    write("panoptils", [(who(f), part[who(f)[5:7]], str(f)) for k in files for f in files[k] if not (k == "expanded" and part[who(f)[5:7]] == "test")])
if a.rings:                        # names look like P1_D10_10_10_9.png. The set never says what P is, so whole P codes are kept aside
    part = {"P2": "test", "P7": "test", "P3": "validation"}
    write("rings", [(f.name.split("_")[0], part.get(f.name.split("_")[0], "train"), str(f)) for f in sorted(Path(a.rings).rglob("*.png")) if f.parent.name == "IMAGES" and not f.name.startswith("._")])
