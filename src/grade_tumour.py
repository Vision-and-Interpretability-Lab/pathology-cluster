"""How likely is tumour in each tile of the grade study? Our own tumour map (runs/tumour-map, learned on TCGA) answers for the 0.5 micron tiles of full.py
(features-full/h-optimus-0, up to 12,000 random clean tiles a slide), and the other zooms (<slide>.z025, .z100, .z200) take the answer of the same place.

    python src/grade_tumour.py --task kidney_grade --out runs/grade-tumour

Writes features/grade-tumour/<slide>.npz, for each zoom in the order of its tile file:
    <zoom>        chance of tumour from 0 to 1, NaN where it is not known well enough (see COVER)
    <zoom>_cover  share of the 0.5 micron places under the tile that have a score: 1 or 0 for z050 and z025, in steps of 1/4 for z100, 1/16 for z200
    <zoom>_xy     the tile corners, so a reader can check that its numbers are in the same order
A zoom whose numbers are missing is left out of the file and its reason is in result.json. The map has never been checked on SORCE: result.json gives, per zoom,
the tiles, the tiles with a score, the tumour tiles and the slides with too few of them (grade.LEAST), also per part; runs/grade-qc shows some.
The place of a tile is its corner divided by the 0.5 step of the slide (from full/<dataset>/<slide>.npz): coarse corners lie on a grid 2 or 4 steps wide, and a
0.25 corner is a quarter step inside its 0.5 tile, so all land in the right 0.5 cell.
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from safetensors.torch import load_file
from grade import CUT, LEAST, Study, numbers, release, tiles_file
from keep import Run, put
from tiles import DEV, net
from train_heads import safe

COVER = .5                                                       # a coarse tile needs half of its 0.5 micron places scored
ZOOMS = {"z050": 1, "z025": 1, "z100": 2, "z200": 4}           # z050 tiles along one side of a tile of this zoom (z025 lies in the middle of one z050 tile)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--task", default="kidney_grade"); p.add_argument("--out", required=True); p.add_argument("--map", default="runs/tumour-map/best.pt"); a = p.parse_args(); run = Run(a.out); run.lines(keep=0); t0 = time.time()
    c = torch.load(a.map, map_location=DEV, weights_only=True); m = net(c["kind"], len(c["mean"])).to(DEV).eval(); m.load_state_dict(c["state"]); out = Path("features/grade-tumour"); out.mkdir(parents=True, exist_ok=True)
    st = Study(a.task); where = {r: "validation" if p < 0 else f"part {p + 1}" for r, p in zip(st.slide, st.part)}; rel = release()      # counts per zoom and per part
    share, missing, count = {}, {}, {z: dict(tiles=0, scored=0, tumour=0, slides=0, too_few=0, too_few_by_part={}) for z in ZOOMS}; rows = [dict(dataset=d, slide=q) for d, q in zip(st.dataset, st.slide)]
    for k, r in enumerate(rows, 1):
        files = {z: numbers(z, r["dataset"], r["slide"]) for z in ZOOMS}; gone = [z for z, f in files.items() if not f.exists()]
        if gone: missing[r["slide"]] = {z: "no numbers for this zoom" for z in gone}
        if "z050" in gone: continue                                # nothing to score from
        f = {z: load_file(q) for z, q in files.items() if z not in gone}; step = int(np.load(tiles_file("z050", r["dataset"], r["slide"]).with_suffix(".npz"))["step"]); at = {z: q["coords"].numpy() // step for z, q in f.items()}      # the place of a tile, counted in 0.5 micron tiles
        with torch.inference_mode(): s = torch.sigmoid(torch.cat([m((x.to(DEV).float() - c["mean"]) / c["std"])[:, 0] for x in f["z050"]["features"].split(65536)])).cpu().numpy()
        w, h = (max(q[:, d].max() for q in at.values() if len(q)) + 5 for d in (0, 1)); field = np.full((h, w), np.nan, np.float32); field[at["z050"][:, 1], at["z050"][:, 0]] = s; res = {}
        for z, n in ZOOMS.items():
            if z not in f: continue
            q = np.stack([field[at[z][:, 1] + j, at[z][:, 0] + i] for j in range(n) for i in range(n)]); ok = ~np.isnan(q); cover = ok.mean(0)      # the mean of the 0.5 places inside
            res[z] = np.where(cover >= COVER, np.nansum(q, 0) / np.maximum(1, ok.sum(0)), np.nan).astype(np.float32); res[f"{z}_cover"] = cover.astype(np.float32); res[f"{z}_xy"] = f[z]["coords"].numpy()
            if len(res[z]) != len(f[z]["features"]): raise SystemExit(f"{r['slide']} {z}: {len(res[z])} scores for {len(f[z]['features'])} tiles")
            t = int((np.isfinite(res[z]) & (res[z] > CUT) & (res[z] <= 1)).sum())      # as grade.tumour counts
            cz = count[z]; cz["tiles"] += len(q[0]); cz["scored"] += int((cover >= COVER).sum()); cz["tumour"] += t; cz["slides"] += 1; cz["too_few"] += t < LEAST      # not k: that counts the slides for progress
            if t < LEAST: w = where.get(r["slide"], "not in the task"); cz["too_few_by_part"][w] = cz["too_few_by_part"].get(w, 0) + 1
        res["release"] = np.array(rel); put(out / f"{safe(r['slide'])}.npz", lambda f: save(f, res)); share[r["slide"]] = round(float((s > CUT).mean()), 3); run.progress(0, k, len(rows))
    v = np.array(list(share.values())); print(f"share of tumour tiles in a slide: median {np.median(v):.2f}, a tenth of the slides under {np.quantile(v, .1):.2f}, a tenth over {np.quantile(v, .9):.2f}", flush=True)
    for z, q in count.items(): print(z, q, flush=True)
    run.log(ep=0, loss=0., sec=round(time.time() - t0), slides=len(rows)); put(run.d / "result.json", lambda f: f.write_text(json.dumps(dict(median_share=float(np.median(v)), count=count, cover=COVER, cut=CUT, least=LEAST, release=rel, missing=missing, share=share), indent=1))); run.done()


def save(path, d):
    with open(path, "wb") as f: np.savez(f, **d)


if __name__ == "__main__": main()
