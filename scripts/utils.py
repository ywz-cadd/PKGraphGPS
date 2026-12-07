import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
import random
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit import Chem, RDLogger
import os
import torch
import yaml
import math

RDLogger.DisableLog("rdApp.*")

GAUSSIAN_NLL_CONST = 0.5 * math.log(2.0 * math.pi)


def makedirs(dirname):
    if not os.path.exists(dirname):
        os.makedirs(dirname)


def seed_everything(seed):
    print(f"Global seed set to {seed}")
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # multi-GPU
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True  # torch < 1.9
    torch.use_deterministic_algorithms(True)  # torch >= 1.9


def _load_dose_values(train_data, dose_column="Dose[mg/kg]"):
    if isinstance(train_data, (str, os.PathLike)):
        train_data = pd.read_csv(train_data)

    if isinstance(train_data, pd.DataFrame):
        if dose_column not in train_data.columns:
            raise ValueError(f"{dose_column} not found in training data.")
        dose_values = train_data[dose_column].to_numpy(dtype=float)
    else:
        dose_values = np.asarray(train_data, dtype=float)

    dose_values = dose_values[np.isfinite(dose_values)]
    if len(dose_values) == 0:
        raise ValueError("No finite dose values found.")
    return dose_values


def sample_pbpk_doses_from_training_distribution(
    train_data,
    n_samples,
    dose_column="Dose[mg/kg]",
    seed=None,
    min_dose=1e-4,
    max_dose=100.0,
    round_digits=4,
    jitter_fraction=0.0,
):
    """Sample PBPK doses from the empirical dose distribution of train data.

    The default behavior is bootstrap sampling with replacement from observed
    training doses, followed by clipping to a positive PBPK-compatible range.
    Optional multiplicative log-normal jitter can be used to avoid too many
    duplicate doses while preserving the empirical scale.
    """
    if n_samples <= 0:
        return np.array([], dtype=float)
    if min_dose <= 0:
        raise ValueError("min_dose must be positive for PBPK simulation.")
    if max_dose <= min_dose:
        raise ValueError("max_dose must be greater than min_dose.")
    if jitter_fraction < 0:
        raise ValueError("jitter_fraction must be >= 0.")

    dose_values = _load_dose_values(train_data, dose_column=dose_column)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(dose_values, size=n_samples, replace=True).astype(float)

    if jitter_fraction > 0:
        noise = rng.normal(loc=0.0, scale=jitter_fraction, size=n_samples)
        sampled = sampled * np.exp(noise)

    sampled = np.clip(sampled, min_dose, max_dose)
    if round_digits is not None:
        sampled = np.round(sampled, round_digits)
        sampled = np.clip(sampled, min_dose, max_dose)
    return sampled.astype(float)


# Scaffold splitting
def _generate_scaffold(smiles, include_chirality=False):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Unable to parse SMILES: {smiles}")
    scaffold = MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    return scaffold


def generate_scaffold_labels(dataset, include_chirality=False):
    """Return one Murcko scaffold label per dataset row."""

    if "SMILES" not in dataset:
        raise ValueError("The data table is missing the SMILES column.")

    scaffold_cache = {}
    labels = []
    for smiles in dataset.SMILES.values:
        if smiles not in scaffold_cache:
            scaffold_cache[smiles] = _generate_scaffold(
                smiles,
                include_chirality=include_chirality,
            )
        labels.append(scaffold_cache[smiles])
    return np.asarray(labels, dtype=object)


def generate_scaffolds(dataset):
    """
    the type of dataset is the DataFrame class
    """
    scaffolds = {}
    dataset_len = len(dataset)
    # print(f"the length of dataset is {dataset_len}")

    # print("About to generate scaffolds")
    for idx, scaffold in enumerate(generate_scaffold_labels(dataset)):
        if scaffold not in scaffolds:
            scaffolds[scaffold] = [idx]
        else:
            scaffolds[scaffold].append(idx)

    # Sort from largest to smallest scaffold sets
    scaffolds = {key: sorted(value) for key, value in scaffolds.items()}
    scaffold_sets = [
        scaffold_set
        for (_, scaffold_set) in sorted(
            scaffolds.items(), key=lambda x: (len(x[1]), x[1][0]), reverse=True
        )
    ]
    return scaffold_sets


def scaffold_split(dataset, valid_size, test_size, seed=None):
    train_size = 1.0 - valid_size - test_size
    scaffold_sets = generate_scaffolds(dataset)

    train_cutoff = train_size * len(dataset)
    valid_cutoff = (train_size + valid_size) * len(dataset)
    train_idxs = []
    valid_idxs = []
    test_idxs = []

    # Randomly shuffle the scaffolds
    if seed is not None:
        random.seed(seed)
        random.shuffle(scaffold_sets)

    print("Sorting scaffold sets")
    for scaffold_set in scaffold_sets:
        if len(train_idxs) + len(scaffold_set) > train_cutoff:
            if len(train_idxs) + len(valid_idxs) + len(scaffold_set) > valid_cutoff:
                test_idxs += scaffold_set
            else:
                valid_idxs += scaffold_set
        else:
            train_idxs += scaffold_set
    return train_idxs, valid_idxs, test_idxs


def _is_logit_f_target(target_name):
    return target_name is not None and "logitf" in str(target_name).lower()


def _log10_odds_to_log10_fraction(values):
    z = np.asarray(values, dtype=float) * np.log(10.0)
    return -np.logaddexp(0.0, -z) / np.log(10.0)


def evaluate(y_true, y_pred, target_name=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    assert y_true.shape == y_pred.shape

    if _is_logit_f_target(target_name):
        metric_true = _log10_odds_to_log10_fraction(y_true)
        metric_pred = _log10_odds_to_log10_fraction(y_pred)
    else:
        metric_true = y_true
        metric_pred = y_pred

    # rmse
    mse = mean_squared_error(y_true, y_pred)

    log_residuals = metric_pred - metric_true
    abs_log_residuals = np.abs(log_residuals)

    # 2. Compute AAFE (Absolute Average Fold Error)
    # Formula: 10^(mean(|lg_pred - lg_obs|))
    aafe = 10 ** (np.mean(abs_log_residuals))

    fold_tolerance = 1e-12
    pct_within_2fold = np.mean(abs_log_residuals <= np.log10(2) + fold_tolerance) * 100
    pct_within_5fold = np.mean(abs_log_residuals <= np.log10(5) + fold_tolerance) * 100

    return {
        "RMSE": np.sqrt(mse),
        "AAFE": aafe,
        "within_2_fold_error": pct_within_2fold,
        "within_5_fold_error": pct_within_5fold,
    }


def save_model_state(ckpt_dir, model):
    ckpt_path = os.path.join(ckpt_dir, model.model_name + ".pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved {model.model_name} to {ckpt_path}.")


def save_config(args, save_dir):
    config_dict = vars(args)
    with open(os.path.join(save_dir, "config.yaml"), "w", encoding="utf-8") as f:
        # Write the dictionary to the file using yaml.dump
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
    print(f'Configuration saved to {os.path.join(save_dir, "config.yaml")}')


def load_model_state(ckpt_path, model, device):
    if not os.path.exists(ckpt_path):
        print(("Checkpoint " + ckpt_path + " does not exist."))
        return
    ckpt = torch.load(ckpt_path, map_location=device)  # weights_only=True,
    model.load_state_dict(ckpt)
    print(f"Successfully loaded model from {ckpt_path}")


# K-fold splitting
def get_k_fold_data(k, i, dataset_index):
    assert k > 1
    fold_size = len(dataset_index) // k
    trainSeq = []
    validSeq = []
    for j in range(k):
        if i == j:
            validSeq.extend(list(range(j * fold_size, (j + 1) * fold_size)))
        else:
            trainSeq.extend(list(range(j * fold_size, (j + 1) * fold_size)))
    train_idx, valid_idx = dataset_index[trainSeq], dataset_index[validSeq]
    print(
        f"Fold size: {fold_size}; using fold {i} for validation; "
        f"training size: {len(train_idx)}, validation size: {len(valid_idx)}"
    )
    return train_idx, valid_idx


def get_scaffold_folds(dataset, k, seed=None):
    assert k > 1

    scaffold_sets = generate_scaffolds(dataset)
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(scaffold_sets)

    scaffold_sets = sorted(scaffold_sets, key=len, reverse=True)
    folds = [[] for _ in range(k)]
    fold_sizes = [0 for _ in range(k)]

    for scaffold_set in scaffold_sets:
        fold_idx = min(range(k), key=lambda idx: fold_sizes[idx])
        folds[fold_idx].extend(scaffold_set)
        fold_sizes[fold_idx] += len(scaffold_set)

    folds = [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]
    # print(f"scaffold fold sizes: {fold_sizes}")
    return folds


def get_scaffold_k_fold_data(folds, k, i):
    assert 0 <= i < k
    valid_idx = folds[i]
    train_idx = np.array(
        sorted(
            idx for fold_idx, fold in enumerate(folds) if fold_idx != i for idx in fold
        ),
        dtype=np.int64,
    )
    # print(
    #     f"use fold {i} as valid, train size: {len(train_idx)}, "
    #     f"valid size: {len(valid_idx)}"
    # )
    return train_idx, valid_idx


def task_balanced_mse(y_pred, y_true, mask):
    # Replace missing targets before subtraction to avoid NaN gradients.
    y_true = y_true.nan_to_num(nan=0.0)
    sq_error = (y_pred - y_true).pow(2)
    sq_error = torch.where(mask, sq_error, torch.zeros_like(sq_error))
    task_counts = mask.sum(dim=0)
    valid_tasks = task_counts > 0
    if not torch.any(valid_tasks):
        return sq_error.sum() * 0.0

    task_loss = sq_error.sum(dim=0)[valid_tasks] / task_counts[valid_tasks].float()
    return task_loss.mean()


def get_loss_func(args):
    loss_name = "task_balanced_mse"

    def default_loss(input, target, mask):
        return task_balanced_mse(input, target, mask)

    loss_func = default_loss
    print(f"Loaded loss function: {loss_name}")

    return loss_func


def compute_loss(y_pred, y_true, loss_func=None):
    mask = ~torch.isnan(y_true)
    y_true = y_true.nan_to_num(nan=0.0)
    if loss_func is not None:
        loss = loss_func(y_pred, y_true, mask)
    else:
        loss = task_balanced_mse(y_pred, y_true, mask)

    return loss
