# SCAD Alternative Hypothesis Experiments

This folder contains the code we used to test an alternative explanation for SCAD's results. The paper attributes the gain of the NIA module to its interest-activation mechanism. Our alternative hypothesis is that the gain comes from the content of the neighbour sequences themselves, and that the activation mechanism is not needed.

The code is a copy of `src/` with a few command-line switches added. With the default switches it runs exactly the original SCAD model. Nothing in `src/` is modified.

## Prerequisites

- Python 3
- torch>=2.0
- d2l
- tqdm

## Getting Started

### Installation

- Clone this repository `git clone https://github.com/Denny-Cui/csci567-SCAD.git`
- Create the environment from the file in the repository root: `conda env create -f environment.yml`, then `conda activate scad`
- `environment.yml` installs the CUDA 12.1 build of PyTorch. On a machine without an NVIDIA GPU, install the CPU build of PyTorch instead, then `pip install d2l tqdm`. The code runs on CPU, but training is much slower.

### Dataset

The experiments use the two datasets already included in `datasets/` (`yoochoose` and `lfm`). No download is needed.

**All commands below are run from the repository root**, not from inside this folder, because the code reads `datasets/` relative to the current directory.

### Experiment versions

Each run is one combination of the switches below. The defaults reproduce the original SCAD model.

| Version | Switches | What changes |
| --- | --- | --- |
| 1. Original SCAD | (none) | Nothing. Reproduces the paper's model. |
| 2. Self-neighbour | `--neighbor_mode self` | Each user's 5 neighbour sequences are replaced by copies of the user's own 7 input items. No outside information. |
| 3. Mean pooling (main experiment) | `--nia_mode mean` | NIA's activation step is replaced by a plain average of each neighbour's hidden states. No learned weights, no conditioning on the user. |
| 4. Random neighbours | `--neighbor_mode random` | Each user gets 5 neighbours drawn at random from all users, fixed for the whole run. |

`--nia_mode mean_noattn` is an extra variant of version 3 that also skips the self-attention layer after NIA.

### Training

You can use `python3 alternative_hypothesis/main.py --p train --dataset {dataset_name} --seed {seed}` to train a model. Training is followed by testing on the test split, so one command gives you the final numbers.

For example, you can use `python3 alternative_hypothesis/main.py --p train --dataset lfm --seed 4719` to train the original SCAD model on the Lfm-1b dataset.

To train another version, add its switches:

```
python3 alternative_hypothesis/main.py --p train --dataset lfm --seed 4719 --neighbor_mode self
python3 alternative_hypothesis/main.py --p train --dataset lfm --seed 4719 --nia_mode mean
python3 alternative_hypothesis/main.py --p train --dataset lfm --seed 4719 --neighbor_mode random
```

For `yoochoose` and `lfm`, the hyperparameters are fixed in `main.py` to match the original code: batch size 64, hidden size 128, 2 GRU layers, learning rate 0.001, and k = 3 for Yoochoose or k = 6 for Lfm-1b. The other hyperparameter arguments only apply to your own datasets.

Training runs for at most 100 epochs and stops early when neither the validation HR@5 nor NDCG@5 has improved for 3 epochs in a row. The checkpoint with the best validation NDCG@5 is kept.

As a reference, one run took about 9.5 minutes on Lfm-1b and 6.5 minutes on Yoochoose on a 10 GB slice of an A100 GPU.

### Testing

To test a trained model, you should first train it with the same `--dataset`, `--seed`, `--nia_mode` and `--neighbor_mode`. The checkpoint is loaded from `save_model/` by a name built from these values.

For example, after training the command above, you can use `python3 alternative_hypothesis/main.py --p test --dataset lfm --seed 4719` to test the same model again.

### Running the full experiment

We ran 2 datasets × 4 versions × 5 seeds (4719, 1, 2, 3, 4). The loop below runs all of them in bash (on Windows, use WSL or Git Bash):

```
mkdir -p logs
for d in lfm yoochoose; do
  for s in 4719 1 2 3 4; do
    for v in "activation original" "activation self" "mean original" "activation random"; do
      set -- $v
      python3 alternative_hypothesis/main.py --p train --dataset $d --seed $s \
        --nia_mode $1 --neighbor_mode $2 > logs/${d}_$1_$2_s${s}.log 2>&1
    done
  done
done
```

### Outputs

Every run writes to the current directory:

- `save_model/{dataset}_SCAD_5_k{k}_nia-{nia_mode}_nb-{neighbor_mode}_s{seed}.pth`: the best checkpoint. Each version and seed gets its own file, so runs never overwrite each other.
- `results.csv`: one row per run, appended. This is the file to analyse.
- `note.txt` and `process.txt`: the same log files as the original code.

The columns of `results.csv`:

| Column | Meaning |
| --- | --- |
| `dataset`, `nia_mode`, `neighbor_mode`, `seed` | Which run this row is. The version is set by `nia_mode` and `neighbor_mode`. |
| `lr`, `k` | Learning rate and number of interests used. |
| `epochs_run`, `best_epoch` | Epochs trained, and the epoch whose checkpoint was tested. Empty for test-only runs. |
| `best_valid_hr`, `best_valid_ndcg` | Best validation HR@5 and NDCG@5 during training. Empty for test-only runs. |
| `test_hr`, `test_ndcg` | Test HR@5 and NDCG@5. |

Our own results are in `alternative_hypothesis/results/results.csv`.

### Reproducibility

`--seed` sets the seeds of `random`, NumPy, PyTorch and the training data loader, and turns off `cudnn.benchmark`. The seed is set again before testing, because the multi-interest routing draws random numbers at every forward pass. Running the same command twice gives the same numbers on CPU. On GPU, small differences can remain because some GPU operations are not deterministic.

### Train on your own datasets

Prepare the same two files described in the main README and put them in `datasets/{dataset_name}/`:

- user_item_8: nine numbers in a line `<user_id>` `<item_id1> ... <item_id8>`
- user_item_neigh: ten numbers in a line `<user_id>` `<neigh_id>` `<item_id1> ... <item_id8>`, with exactly 5 neighbours per user, in the same user order as user_item_8

Then use the same commands with `--dataset {dataset_name}`. For a dataset other than `yoochoose` and `lfm`, the hyperparameters come from the command-line arguments (`--lr`, `--k`, `--batch_size` and so on).
