# SCAD: A Lightweight Recommendation Model based on Multi-interest

 [Xiang Lin](xlin3364@usc.edu), [Zherui Li](zheruil@usc.edu), [Shao-Yuan Huang](shuang93@usc.edu), [Xiaotong Cui](cuixiaot@usc.edu)

## Project Overview

This CSCI 567 project reproduces SCAD on Yoochoose and Lfm-1b and tests why its NIA module improves recommendation performance. The paper attributes the gain to NIA's interest-activation mechanism. We test whether the content of the neighbor sequences can account for the gain even when learned interest activation is replaced by mean pooling.

## Setup

Clone the repository and create the Python 3 environment from the repository root.

```bash
git clone https://github.com/Denny-Cui/csci567-SCAD.git
cd csci567-SCAD
conda env create -f environment.yml
conda activate scad
```

The environment file installs the CUDA 12.1 build of PyTorch. For CPU-only setup, install the CPU build of PyTorch 2.x and install the remaining dependencies with `pip install d2l tqdm`. Training on CPU is substantially slower.

## Datasets

The repository includes Yoochoose (`yoochoose`) and Lfm-1b (`lfm`) under `datasets/`.

For a custom dataset, put both files below in `datasets/{dataset_name}/`. Use the same user order in both files and provide exactly five neighbors per user in `user_item_neigh.csv`.

| File | Fields per line |
| --- | --- |
| `user_item_8.csv` | `<user_id> <item_id1> ... <item_id8>` |
| `user_item_neigh.csv` | `<user_id> <neigh_id> <item_id1> ... <item_id8>` |

Each row in `user_item_neigh.csv` contains the eight items associated with that neighbor. Pass the custom dataset's directory name to `--dataset` for both training and testing.

## Reproduce the Original SCAD Model

The examples below use the original entry point, `src/main.py`. Run them from the repository root. The original code saves checkpoints to `save_model/` but does not create that folder, so create it first. Run the training command before the test command, because testing loads the checkpoint saved by training.

```bash
mkdir -p save_model
python3 src/main.py --p train --dataset lfm
python3 src/main.py --p test --dataset lfm
```

Replace `lfm` with `yoochoose` or a custom dataset name. See the original code for the available hyperparameters.

## Test the Alternative Hypothesis

Run the commands in this section from the repository root. The experiment entry point, `alternative_hypothesis/main.py`, resolves `datasets/` relative to the current directory. Its default settings reproduce the original SCAD model and provide the baseline for the ablations.

| Experiment | `--nia_mode` | `--neighbor_mode` | What it tests |
| --- | --- | --- | --- |
| Original SCAD | `activation` | `original` | Baseline with learned interest activation and the original neighbors. |
| Self-neighbor | `activation` | `self` | Replaces the five neighbor sequences with copies of the user's own seven input items to test the contribution of information from other users. |
| Mean pooling | `mean` | `original` | Averages each neighbor's hidden states without user conditioning, keeping the original neighbors. This is the main test of learned interest activation. |
| Random neighbors | `activation` | `random` | Uses five randomly drawn neighbors per user, fixed for the run, to test the contribution of the original neighbor selection. |

The optional `--nia_mode mean_noattn` variant also skips the self-attention layer after NIA.

### Train and evaluate one configuration

Training automatically evaluates the best checkpoint on the test split. For example, the first command runs the baseline, and the second runs the mean-pooling ablation on the same dataset and seed.

```bash
python3 alternative_hypothesis/main.py --p train --dataset lfm --seed 4719
python3 alternative_hypothesis/main.py --p train --dataset lfm --seed 4719 --nia_mode mean
```

To evaluate a saved checkpoint again, use `--p test` and match the dataset, seed, NIA mode, and neighbor mode used for training.

```bash
python3 alternative_hypothesis/main.py --p test --dataset lfm --seed 4719 --nia_mode mean
```

For Yoochoose and Lfm-1b, the experiment entry point fixes the batch size at 64, the hidden size at 128, the GRU depth at two layers, and the learning rate at 0.001. The number of interests is three for Yoochoose and six for Lfm-1b. For custom datasets, settings such as `--lr`, `--k`, and `--batch_size` come from the command line.

Training runs for up to 100 epochs and stops early after three consecutive epochs in which neither validation HR@5 nor validation NDCG@5 improves. The saved checkpoint is selected by validation NDCG@5. On a 10 GB slice of an A100, reference runs took about 9.5 minutes for Lfm-1b and 6.5 minutes for Yoochoose.

### Reproduce the full experiment

Run the two datasets, four configurations, and five seeds in Bash. On Windows, use WSL or Git Bash.

```bash
mkdir -p logs
for dataset in lfm yoochoose; do
  for seed in 4719 1 2 3 4; do
    for version in "activation original" "activation self" "mean original" "activation random"; do
      read -r nia_mode neighbor_mode <<< "$version"
      python3 alternative_hypothesis/main.py --p train --dataset "$dataset" --seed "$seed" \
        --nia_mode "$nia_mode" --neighbor_mode "$neighbor_mode" \
        > "logs/${dataset}_${nia_mode}_${neighbor_mode}_s${seed}.log" 2>&1
    done
  done
done
```

The seed controls Python's `random`, NumPy, PyTorch, and the training data loader. The code disables cuDNN benchmarking and resets the seed before testing because multi-interest routing samples random numbers on each forward pass. Repeated CPU runs with the same configuration are reproducible. Small differences can occur on GPU.

### Outputs and reported results

| Output | Contents |
| --- | --- |
| `save_model/{dataset}_SCAD_5_k{k}_nia-{nia_mode}_nb-{neighbor_mode}_s{seed}.pth` | Best checkpoint for the specified dataset, modes, and seed. |
| `results.csv` | One appended row per run. |
| `note.txt`, `process.txt` | Logs also written by the original implementation. |
| `logs/` | Per-run console logs from the full experiment command above. |

The results table records the dataset, modes, and seed (`dataset`, `nia_mode`, `neighbor_mode`, `seed`), hyperparameters (`lr`, `k`), training and checkpoint epochs (`epochs_run`, `best_epoch`), best validation scores (`best_valid_hr`, `best_valid_ndcg`), and test HR@5 and NDCG@5 (`test_hr`, `test_ndcg`). Epoch and validation fields are empty for test-only runs.
