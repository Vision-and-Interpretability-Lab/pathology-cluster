# Pathology training on a Slurm cluster

Trains slide models for kidney, lung and glioma from tiles that were cut and cleaned beforehand. Everything goes through `slurm.sh`, run on the login machine. The queue, dashboard and upload scripts follow [aarush-dev/bitssl-cluster](https://github.com/aarush-dev/bitssl-cluster).

**Status:** tried with made-up slides and a stand-in for Slurm and Hugging Face, on a computer with no graphics card. It has not run on a cluster yet, so do not skip `bash slurm.sh test`.

**Only training and validation run here.** Outside tests stay closed until a choice is agreed. The queue has no command for them, and their slides are not downloaded.

This repo holds code only. Tiles, labels, weights, results and keys never go into git.

## The runs

| Group | Runs | Question |
| --- | --- | --- |
| `read` | 5 | None: reads each tile once and saves the numbers for the small heads |
| `heads` | 17 | Kidney, lung and glioma jobs with small heads, three base models on kidney grade, and 30, 100 and 300 patients |
| `tuned` | 5 | Does tuning H-optimus-0 on SORCE kidney slides beat the unchanged model? |
| `scratch` | 5 | How much does a ready-made model help at all? An ordinary network from a random start |
| `tuned-tcga`, `scratch-tcga` | 5 each | The same two questions with TCGA patients added |

`all` starts all 42. A `heads` run waits for its `read` run. A tuned or scratch run is one of five folds, so each gets its own graphics card. `bash slurm.sh compare` averages the folds and puts every finished arm in one table, on the same validation patients.

## First time

**1. Get the code and check the space.** Everything takes about 45 GB: 8 for the packages, about 20 for the slides, 12 for the three models and the rest for results. Have 70 GB free.

```bash
cd ~ && git clone https://github.com/Vision-and-Interpretability-Lab/pathology-cluster.git && cd pathology-cluster
df -h . ; quota -s
```

**2. Install and download.**

```bash
bash slurm.sh setup
```

It asks for a **read-only** Hugging Face key, because the tiles are in a private set and two of the models need accepted terms. Make a fine-grained key at https://huggingface.co/settings/tokens, in the account that holds the tiles. Let it read `pathology-slide-tiles` and gated models, and nothing else. It stays hidden and is not saved. Delete the key on Hugging Face when setup is done.

**3. Try one graphics card.**

```bash
bash slurm.sh gpu
bash slurm.sh test                  # real steps at full size. Prints the memory and the hours for each group
bash slurm.sh log                   # wait for TEST PASSED
```

**4. Uploads, if they are wanted.** Results go to `Vail-Holos/pathology-runs`, which is created as private. Save a key that can write to that repo:

```bash
umask 077; read -rsp "Hugging Face key: " K; printf %s "$K" > .hf_token; unset K; echo saved
bash slurm.sh upload
```

Without this file nothing is uploaded. A login saved on the machine is never used.

**5. Start.** Always name the runs. Nothing starts by default.

```bash
bash slurm.sh start 8 all           # 8 graphics cards on one machine. A smaller number works too and usually starts sooner
bash slurm.sh watch
```

Later: `git pull && bash slurm.sh setup`, then `start`. Finished runs are skipped.

## Good to know

- These scripts only touch jobs whose name starts with `pathology`. On a shared account, never run `scancel -u $USER` without a job name.
- `stop` is safe. Tuned and scratch runs continue from the last epoch, heads from the last finished head, and reading from the last slide. In our tests the scores came out the same as without a stop.
- `PENDING` means wait your turn. Cancelling and starting again loses the place in the queue.
- Watch the first 10 minutes of a new run. Memory and path errors show up then.
- Midnight-12k learned from TCGA slides, so its scores on TCGA patients look better than they are. Compare it on SORCE.

Before every push, this must print nothing:

```bash
git grep -nE 'hf_[A-Za-z0-9]{20,}' $(git rev-list --all) -- ; git ls-files | grep -E 'hf_token|HANDOFF'
```
