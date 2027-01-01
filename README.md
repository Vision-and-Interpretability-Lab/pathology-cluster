# Pathology training on a Slurm cluster

Trains slide models for kidney, lung and glioma from tiles that were cut and cleaned beforehand. Everything goes through `slurm.sh`, run on the login machine. The queue, dashboard and upload scripts follow [aarush-dev/bitssl-cluster](https://github.com/aarush-dev/bitssl-cluster).

**Status:** tried with made-up slides and a stand-in for Slurm and Hugging Face, on a computer with no graphics card. It has not run on a cluster yet, so do not skip `bash slurm.sh test`.

**Only training and validation run here.** Outside tests stay closed until a choice is agreed. The queue has no command for them, and their slides are not downloaded.

This repo holds code only. Tiles, labels, weights, results and keys never go into git.

## The runs

| Group | Runs | Question |
| --- | --- | --- |
| `read` | 5 | None: reads each tile once and saves the numbers for the small heads |
| `heads` | 19 | Kidney, lung, glioma, breast type and lymph node jobs with small heads, three base models on kidney grade, and 30, 100 and 300 patients |
| `tuned` | 5 | Does tuning H-optimus-0 on SORCE kidney slides beat the unchanged model? |
| `scratch` | 5 | How much does a ready-made model help at all? An ordinary network from a random start |
| `tuned-tcga`, `scratch-tcga` | 5 each | The same two questions with TCGA patients added |
| `outline` | 21 | Dividing cells, breast tissue and cells, prostate glands, tumour and growth patterns, and nuclei, each with H-optimus-0 unchanged, tuned, and an ordinary network |
| `small` | 11 | Tumour map for kidney, lung and glioma, another for lymph nodes, type of a dividing cell, prostate growth pattern of a patch, and a draft HER2 score |
| `slides` | 2 | None: reads the CAMELYON16 lymph node and TCGA breast slides |

`all` starts all 78. The first 42 start as soon as the test passes. The `outline` and `small` runs join the queue by themselves once their pictures are downloaded and prepared. The dividing cell, prostate patch, lymph node and breast type runs come last: about 1.6 TB of public slides is cut into tiles on the login machine first, a few slides at a time and at low priority, and that takes hours.

The lymph node slides need 90 GB of free space at that point, the prostate patches 45 GB, and the other two 25 GB each. With less, those runs are left out and the page says so. A `heads` run waits for its `read` run. A tuned or scratch run is one of five folds, so each gets its own graphics card. `bash slurm.sh compare` averages the folds and puts every finished arm in one table, on the same validation patients.

## One command

On the login machine:

```bash
cd ~ && { [ -d pathology-cluster ] || git clone -q https://github.com/Vision-and-Interpretability-Lab/pathology-cluster.git; } && cd pathology-cluster && git pull -q && bash slurm.sh go 8 all
```

It checks for 110 GB of free space, asks for one Hugging Face key the first time, prints one link and does the rest in the background: install, download, a test on one graphics card, and then all runs on 8. The runs start only if the test passes. The terminal then shows what is running and waiting, every 2 minutes, and turns into the dashboard when the training starts. You can close the window at any time; `bash slurm.sh wait` brings that view back. Run the same line again at any time: it never cancels or resubmits a job, and skips what is done.

**Before you start,** make one fine-grained key at https://huggingface.co/settings/tokens, in the account that holds the tiles. It is used for everything. It needs:

- write access to your own account and to the `Vail-Holos` organization
- "Read access to public gated repos", with the terms of H-optimus-0 and Virchow accepted

`go` saves the key in `.pathology_token` in this folder once it has passed the check, so you paste it only once. Slurm passes it to the training jobs and keeps a copy with each job. Anyone who can use this cluster account can read the file. Delete it on Hugging Face when the runs are over. A login saved on the machine is never used or changed.

| Private repo, made by itself | What goes there |
| --- | --- |
| `Vail-Holos/pathology-runs` | Scores, logs and trained weights, uploaded while the runs go |
| `<your account>/pathology-runs` | The status page, scores and logs |

**The page** is updated about every 3 minutes, from the first minute, so also while the job waits:

- our job, Slurm's reason, the expected start if Slurm gives one, and how many jobs and GPUs are ahead
- machines up, in maintenance and down, GPUs busy and free, and the whole queue without names
- each run's progress and validation scores, and what the test printed

Slurm's history is kept in `cluster_status.jsonl`. If the page's time is more than 15 minutes old, run `bash slurm.sh page`.

## Step by step instead

```bash
bash slurm.sh setup                 # install and download. Asks for the key if `go` hasn't saved it
bash slurm.sh setup more            # pictures for the outline and small runs
bash slurm.sh gpu
bash slurm.sh test                  # real steps at full size. Prints the memory and the hours for each group
bash slurm.sh log                   # wait for TEST PASSED
bash slurm.sh start 8 all           # a smaller number works too and usually starts sooner
bash slurm.sh watch
```

Results upload by themselves when there is a key. Without one, nothing is uploaded. `bash slurm.sh upload` sends everything so far. Another repo: `HF_REPO=name/repo`.

## Good to know

- These scripts only touch jobs whose name starts with `pathology`. On a shared account, never run `scancel -u $USER` without a job name.
- `stop` is safe. Tuned and scratch runs continue from the last epoch, heads from the last finished head, and reading from the last slide. In our tests the scores came out the same as without a stop.
- `PENDING` means wait your turn. Cancelling and starting again loses the place in the queue.
- Watch the first 10 minutes of a new run. Memory and path errors show up then.
- Midnight-12k learned from TCGA slides, so its scores on TCGA patients look better than they are. Compare it on SORCE.

Before every push, this must print nothing:

```bash
git grep -nE 'hf_[A-Za-z0-9]{20,}' $(git rev-list --all) -- ; git ls-files | grep -E '_token|HANDOFF'
```
