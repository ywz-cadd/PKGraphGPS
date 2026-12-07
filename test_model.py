import os
from scripts.utils import (
    load_model_state,
    seed_everything,
    evaluate,
)
import pandas as pd
from torch.utils.data import DataLoader
import torch
from scripts.pk_dataset import get_dataset
from models import initial_model
from config import get_config

METRIC_COLUMNS = (
    "RMSE",
    "AAFE",
    "within_2_fold_error",
    "within_5_fold_error",
)


def test_one_epoch(model, loader):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for _, batch_data in enumerate(loader):
            output = model(batch_data)
            predictions.append(output.detach().cpu())
            targets.append(batch_data["label"].detach().cpu())
    predictions = torch.cat(predictions, dim=0)
    targets = torch.cat(targets, dim=0)
    return predictions, targets


def ensemble_predict(args, test_loader, checkpoint_dir, device, k=5):
    """Load k fold checkpoints from the model directory and return per-model predictions."""

    fold_predictions, true_values = [], None
    for fold_idx in range(k):
        checkpoint_path = os.path.join(checkpoint_dir, f"model_{fold_idx}.pt")
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

        # Initialize training components
        model = initial_model(args).to(device)
        load_model_state(checkpoint_path, model, device)

        fold_prediction, fold_targets = test_one_epoch(model, test_loader)
        fold_predictions.append(fold_prediction)

        if true_values is None:
            true_values = fold_targets
        elif not torch.allclose(true_values, fold_targets, equal_nan=True):
            raise RuntimeError(
                "The same test set returned different labels during inference across folds."
            )

    return torch.stack(fold_predictions), true_values


def test_model(args, test_loader, checkpoint_dir, device, k=5):
    """Return the average prediction from models trained with five-fold cross-validation."""

    fold_predictions, true_values = ensemble_predict(
        args, test_loader, checkpoint_dir, device, k
    )
    return fold_predictions.mean(dim=0), true_values


def evaluate_predictions(predictions, targets):
    rows = {}

    for idx, target_column in enumerate(args.target_columns):
        task_true = targets[:, idx]
        task_pred = predictions[:, idx]
        mask = torch.isfinite(task_true)

        if (
            int(mask.sum().item()) < 2
            or int(torch.isfinite(task_pred).sum().item()) == 0
        ):
            rows[target_column] = {column: float("nan") for column in METRIC_COLUMNS}
            continue

        evaluation_dict = evaluate(
            task_true[mask].numpy(),
            task_pred[mask].numpy(),
            target_name=target_column,
        )
        rows[target_column] = {
            column: evaluation_dict[column] for column in METRIC_COLUMNS
        }

    result = pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=METRIC_COLUMNS,
    )
    result.index.name = "target"
    return result.astype(float)


def evaluate_metric_model(
    model_save_dir, result_file_name="evaluate_metric_result", k=5
):
    # Load data
    test_data = get_dataset(args)
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=test_data.batch_collate_fn,
    )

    predictions, true_values = test_model(
        args, test_loader, model_save_dir, args.device, k
    )

    result = evaluate_predictions(predictions, true_values)
    target_order = list(args.target_columns)
    result = result.reindex(target_order)
    os.makedirs("results", exist_ok=True)
    result.to_csv(f"results/{result_file_name}.csv")

    # predictions shape: [sample_count, task_count]
    return predictions, result


if __name__ == "__main__":
    # Define initialization parameters
    model_name = "FunctionalGroupPKGraphGPS"  #
    args = get_config(model_name)
    seed_everything(args.seed)
    args.coarse_grain_method = "functional_group"
    args.device = "cuda:0"
    args.dose_transform = "encoder"
    args.gnn_type = "gine"
    args.load_pretrain_model = False
    model_save_dir = f"ckpts/finetune"
    args.data_file_name = "pk_vivo_external_test_data.csv"
    args.task_nums = len(args.target_columns)
    print(f"args: {args}")
    predictions, _ = evaluate_metric_model(model_save_dir)
