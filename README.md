# Pathology training on a Slurm cluster

Trains slide models for kidney, lung and glioma from tiles that were cut and cleaned beforehand. Everything goes through `slurm.sh`, run on the login machine. The queue, dashboard and upload scripts follow [aarush-dev/bitssl-cluster](https://github.com/aarush-dev/bitssl-cluster).

**Status:** tried with made-up slides and a stand-in for Slurm and Hugging Face, on a computer with no graphics card. Every job checks the machine first. If the first three runs all fail before any has made progress, the queue stops by itself and the page says why.

**Only training and validation run here.** Outside tests stay closed until a choice is agreed. The queue has no command for them, and their slides are not downloaded.

This repo holds code only. Tiles, labels, weights, results and keys never go into git. Results on Hugging Face include each run's patient table and its answer for every patient (`table.csv`, `predictions.csv`), with the public research codes, in the private repo only.

## The runs

| Group | Runs | Question |
| --- | --- | --- |
| `read` | 7 | None: reads each tile once and saves the numbers for the small heads |
| `heads` | 46 | Kidney, lung, glioma, breast type and grade, and lymph node jobs with small heads on H-optimus-0 and on Virchow, and kidney grade with Midnight-12k and with 30, 100 and 300 patients, each drawn three times |
| `tuned` | 5 | Does tuning H-optimus-0 on SORCE kidney slides beat the unchanged model? |
| `scratch` | 5 | How much does a ready-made model help at all? An ordinary network from a random start |
| `tuned-tcga`, `scratch-tcga` | 5 each | The same two questions with TCGA patients added |
| `tuned-more` | 50 | The same tuning for every other slide question: kidney relapse and type, glioma grade, IDH and 1p/19q, lung EGFR and type, and breast type and grade |
| `outline` | 21 | Dividing cells, breast tissue and cells, prostate glands, tumour and growth patterns, and nuclei, each with H-optimus-0 unchanged, tuned, and an ordinary network |
| `small` | 10 | Tumour map for kidney, lung and glioma, another for lymph nodes, type of a dividing cell, prostate growth pattern of a patch, and a draft HER2 score |
| `slides` | 3 | None: reads the CAMELYON16 lymph node and TCGA breast slides |
| `research-her2` | 11 | **Research only, not for any product:** the HER2 score from full-detail ADEL slides, with three base models and with tuning |
| `grade-study` | 35 | What else holds kidney grade back, on the tiles of `full-kidney-grade`: the zoom, normal tissue, the worst areas, or the way the grades are learned? See below |

`all` starts all 203, and the 8 extra reading runs that the grade study needs. The first 15 need only SORCE and H-optimus-0 (6 GB), so they start while the rest downloads. Every other run joins the running job by itself once its data is here and checked. A download that fails starts again by itself until it works. When the first three jobs are used up, new ones follow until every run is finished. A run that fails 3 times with the same code is given up, and the page lists it. The `outline` and `small` runs need their pictures prepared first. The dividing cell, prostate patch, lymph node, breast type and full-detail HER2 runs come last: about 2 TB of public slides is cut into tiles on the login machine first, a few slides at a time and at low priority, and that takes hours.

The lymph node slides need 90 GB of free space at that point, the prostate patches 45 GB, and the other three 25 to 30 GB each. With less, those runs are left out and the page says so. A `heads` run waits for its `read` run. A tuned or scratch run is one of five folds. `bash slurm.sh compare` averages the folds and puts every finished arm in one table, on the same validation patients.

## More tiles of each slide

The runs above learn from 270 tiles of each slide. The `full-read`, `full-heads` and `full-tuned` runs ask whether up to 12,000 help, on kidney grade first. They compare 270, 2,000 and all of them on the same patients. `all` leaves them out. The slides are cut on rented computers (`vm_start.sh`, `src/vm.py`) and the tiles fetched once:

```bash
. ./env.sh && "$PY" src/full.py get full-kidney-grade --repo NAME/REPO
bash slurm.sh go 8 all full-read full-heads full-tuned
```

## The kidney grade study

Group `grade-study`, SORCE only, built on the tiles above: what holds kidney grade back besides the number of tiles? Today's 270 tiles (`grade-a0-today`), other zooms (`a2`), only tumour tiles (`a3`), the worst areas (`a4`), the four grades in order (`a5`), nuclei and nucleoli (`a6`), and tuning on tumour tiles with a frozen control (`t1`), compared patient by patient in `runs/grade_study.csv` (`grade-compare`). "All tumour tissue" here means the tumour tiles among up to 12,000 random clean tiles of a slide. `src/full.py trim full-kidney-grade` waits for the T1 runs at 0.5, which read tiles past the first 2,000: it refuses and names them while one is unfinished (`--force` trims anyway). The other zooms are sets of `src/full.py` too (`full-kidney-grade-zooms` cuts the 0.25, 1.0 and 2.0 files from one download of each slide), cut on the same rented computers after `full-kidney-grade`.

`bash slurm.sh go 8 all` also runs them: `grade.sh` in the background fetches the sets that the runs need from the Hugging Face set named in `full.repo` (one line, `NAME/REPO`; until it is there it waits, and the page says why), and starts a usual worker whenever none is at work and runs are ready. It never stops another worker, and a failed query counts as "not known". `full.runs` may name more groups for it, such as `full-read full-heads full-tuned`. The 168 first runs come first: no later run (the extra ones and the grade study) is planned while one of them is ready and unfinished, or starts while one waits, and a first run and a later one never share a GPU, whichever came first. A stop of all training (`runs/STOPPED`, also "two rounds got nothing done") holds for every worker and for `grade.sh` until someone runs `go` again, which lifts it and says so. Every arm but `grade-a0-today` waits for both `full-kidney-grade` and `full-kidney-grade-zooms`. A bundle counts as here only when every file of every slide in it ends where its last tile ends, with a whole JPEG; otherwise `full.py get` fetches it again.

## Against overfitting

- **Whole hospitals are kept apart for TCGA**, between training and validation (`src/tcga_hospitals.csv`) and between the five folds. Every TCGA project is one cancer type, and hospitals stain and scan differently, so a model could otherwise learn the hospital. Everywhere else, patients are kept apart.
- Training shows the hospitals in the same mix for every answer as far as the data allows, and changes the colours as another lab would.
- Dropout, weight decay, soft labels, a falling learning rate, and a stop when new patients no longer gain.
- Every round logs the score on training patients beside the score on new ones, and the gap. `bash slurm.sh compare` shows both, and the score inside single hospitals. A wide gap is written out as a warning.
- Midnight-12k learned from TCGA slides, so it is never scored on them. Virchow learned only from Memorial Sloan Kettering slides, so that hospital's TCGA patients only ever train. The makers of H-optimus-0 don't say which slides they used. That is why Virchow runs beside it on every slide question.

## One command

On the login machine:

```bash
cd ~ && { [ -d pathology-cluster ] || git clone -q https://github.com/Vision-and-Interpretability-Lab/pathology-cluster.git; } && cd pathology-cluster && git pull -q && bash slurm.sh go 8 all
```

It needs about 110 GB of free space for the main runs, and up to 460 GB for everything (an estimate; the lymph node tiles are most of it). It checks for the first 110 GB, asks for one Hugging Face key the first time, prints one link and does the rest in the background: install, download, and the runs on 8 graphics cards, the first of them while the other data still arrives. There is no separate test. The terminal then shows what is running and waiting, every 2 minutes, and turns into the dashboard when the training starts. You can close the window at any time; `bash slurm.sh wait` brings that view back. Run the same line again at any time: it never cancels or resubmits a job, and skips what is done.

**Before you start,** make one fine-grained key at https://huggingface.co/settings/tokens, in the account that holds the tiles. It is used for everything. It needs:

- write access to your own account and to the `Vail-Holos` organization
- "Read access to public gated repos", with the terms of H-optimus-0 and Virchow accepted

`go` saves the key in `.pathology_token` in this folder once it has passed the check, so you paste it only once. Slurm passes it to the training jobs and keeps a copy with each job. Anyone who can use this cluster account can read the file. Delete it on Hugging Face when the runs are over. A login saved on the machine is never used or changed.

**Or with two small keys,** so that no wide key lies on a shared account: put `KEYS=limited` before `bash slurm.sh go`. It asks for

1. a key that can write to one private model repo of yours called `pathology-runs`, and nothing else. It stays in this folder
2. a key that can only read: `pathology-slide-tiles`, `pathology-outlines`, `pathology-cells`, `pathology-her2` and public gated repos. It is used for the download and never saved

Scores and logs then go to the page. Trained weights stay in `runs/` on the cluster.

| Private repo, made by itself | What goes there |
| --- | --- |
| `Vail-Holos/pathology-runs` | Scores, logs and trained weights, uploaded while the runs go |
| `<your account>/pathology-runs` | The status page, scores and logs |

**The page** is updated about every 3 minutes, from the first minute, so also while the job waits:

- our job, Slurm's reason, the expected start if Slurm gives one, and how many jobs and GPUs are ahead
- machines up, in maintenance and down, GPUs busy and free, and the whole queue without names
- free disk space, the quota, what this folder holds, and the limits of this account (`diagnostics.log`), checked by itself from the first minute
- which data has arrived, how many runs wait for the rest, and the last lines of the download log: files, GB, MB/s, time left. All of it live: `bash slurm.sh downloads`
- each run's progress and validation scores

Slurm's history is kept in `cluster_status.jsonl`. If the page's time is more than 15 minutes old, run `bash slurm.sh page`.

## Step by step instead

```bash
bash slurm.sh setup                 # install and download. Asks for the key if `go` hasn't saved it
bash slurm.sh setup more            # pictures for the outline and small runs
bash slurm.sh gpu
bash slurm.sh test                  # if you like: real steps at full size. Prints the memory and the hours for each group
bash slurm.sh start 8 all           # a smaller number works too and usually starts sooner
bash slurm.sh watch
```

Results upload by themselves when there is a key. Without one, nothing is uploaded. `bash slurm.sh upload` sends everything so far. Another repo: `HF_REPO=name/repo`.

## Good to know

- Several runs share one graphics card when their memory fits (`gib` in experiments.json is an estimate, `SIDE=1` turns this off). A run that fails is tried again with more room.
- How busy each card is and its memory are logged every 10 seconds in `runs/gpu_usage.csv`, with a summary in each run's `gpu.json` and `memory.json`.
- On a shared computer without Slurm: `python run.py NAME+NAME --polite` (needs psutil) starts nothing new while someone else's Python program is on the card or `runs/PAUSE` exists.
- These scripts only touch jobs whose name starts with `pathology`. On a shared account, never run `scancel -u $USER` without a job name.
- `stop` is safe. Tuned and scratch runs continue from the last epoch, heads from the last finished head, and reading from the last slide. In our tests the scores came out the same as without a stop.
- `PENDING` means wait your turn. Cancelling and starting again loses the place in the queue.
- Watch the first 10 minutes of a new run. Memory and path errors show up then.

Before every push, this must print nothing:

```bash
git grep -nE 'hf_[A-Za-z0-9]{20,}' $(git rev-list --all) -- ; git ls-files | grep -E '_token|HANDOFF'
```
