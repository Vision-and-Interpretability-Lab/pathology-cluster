"""Turns our label files into one small table per task, in tasks/. Unknown labels are left out, never guessed.

    python make_tasks.py --data data/pathology-slide-tiles
"""
import argparse
from pathlib import Path
import pandas as pd
import fair

p = argparse.ArgumentParser(); p.add_argument("--data", default="data/pathology-slide-tiles"); p.add_argument("--out", default="tasks"); a = p.parse_args()
D, L, OUT = Path(a.data), Path(a.data) / "labels", Path(a.out); OUT.mkdir(exist_ok=True)
read = lambda f, **k: pd.read_csv(f, dtype=str, keep_default_na=False, **k)
s = read(D / "slides.csv"); every = s[s.status == "on Hugging Face"][["dataset", "slide_id", "patient_id", "split"]].copy(); every["split"] = [fair.split(*r) for r in zip(every.dataset, every.patient_id, every.split)]; s = every[every.patient_id != ""]      # TCGA: whole hospitals in validation
key = ["dataset", "patient_id"]
lab = s.merge(read(L / "labels.csv")[["dataset", "slide_id", "type", "kidney_low_high", "egfr"]], on=["dataset", "slide_id"], how="left", validate="1:1")
kid = s.merge(read(L / "labels_kidney.csv"), on=key, validate="m:1")
rel = s.merge(read(L / "labels_kidney_outcome.csv").drop(columns="split"), on=key, validate="m:1").merge(read(L / "labels_kidney.csv")[[*key, "subtype"]], on=key)
gli = s.merge(read(L / "labels_glioma_genes.csv").drop(columns="split"), on=key, validate="m:1")
alc = s.merge(read(L / "labels_egfr_alchemist.csv").drop(columns="split"), on=key, validate="m:1")


def save(name, d, label=None):
    d = d.copy()
    if label is not None: d = d.assign(label=label); d = d[d.label.notna() & (d.label != "")]
    cols = ["dataset", "slide_id", "patient_id", "split"] + (["label"] if label is not None else ["time", "event"])
    if d.groupby("patient_id").split.nunique().max() > 1: raise SystemExit(f"{name}: a patient is in two splits")
    d[cols].to_csv(OUT / f"{name}.csv", index=False)
    print("\n" + name); print(d.groupby(["split", "dataset", "label" if label is not None else "event"]).size().unstack(fill_value=0).to_string())


tcga_kidney = lab[lab.dataset.isin(["tcga_kirc", "tcga_kirp", "tcga_kich"])]
# type learns from TCGA only, so all of SORCE can be its outside test. SORCE has no chromophobe
sorce = every[every.dataset == "sorce"].merge(read(L / "labels.csv")[["dataset", "slide_id", "type"]], on=["dataset", "slide_id"], validate="1:1")      # known for each slide, even without a patient row
sorce["patient_id"] = sorce.patient_id.where(sorce.patient_id != "", sorce.slide_id)
save("kidney_type", pd.concat([tcga_kidney.assign(label=tcga_kidney.type), sorce.assign(split="test", label=sorce.type)]), lambda d: d.label)
isup = kid[kid.isup.isin(list("1234")) & (kid.subtype != "papillary")]; isup = isup.assign(label=isup.isup.map(lambda g: "low" if g in "12" else "high"))
save("kidney_grade", isup, lambda d: d.label)
kirc = lab[lab.dataset == "tcga_kirc"]
save("kidney_grade_with_tcga", pd.concat([isup, kirc.assign(label=kirc.kidney_low_high)]), lambda d: d.label)      # TCGA used an older grading system, so this is the second try
r = rel[rel.subtype != "papillary"]; months = r.dfs_time.astype(float) / r.dfs_time_unit.map(lambda u: 30.44 if u.startswith("days") else 1.)
save("kidney_relapse", r.assign(time=months.round(2), event=r.dfs_event.astype(int)))
lung = lab[lab.type.isin(["adenocarcinoma", "squamous cell"])]; save("lung_type", lung, lambda d: d.type)
e = pd.concat([lab[~lab.dataset.eq("alchemist_alch")], alc.assign(type=lab.set_index("slide_id").type.reindex(alc.slide_id).values)])
save("lung_egfr", e[(e.type == "adenocarcinoma") & e.egfr.isin(["mutated", "not found"])], lambda d: d.egfr)
save("glioma_idh", gli, lambda d: d.idh)
# lower grade project alone: the two TCGA projects differ in look, and nearly every glioblastoma is wild type
save("glioma_idh_lgg_only", gli[gli.dataset == "tcga_lgg"], lambda d: d.idh)
mut = gli[gli.idh == "Mutant"]; save("glioma_1p19q", mut, lambda d: d.codel_1p19q)
# every grade 4 slide comes from the glioblastoma project, so a head could learn the project instead. Grades 2 and 3 only
save("glioma_grade", mut[(mut.dataset == "tcga_lgg") & mut.grade.isin(["G2", "G3"])], lambda d: d.grade)
