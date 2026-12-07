import os
from scripts.utils import (
    scaffold_split,
    get_scaffold_k_fold_data,
    save_model_state,
    load_model_state,
    save_config,
    makedirs,
    seed_everything,
    compute_loss,
    get_loss_func,
    get_scaffold_folds,
)
import pandas as pd
from scripts.pk_dataset import get_dataset
from torch import nn, optim
import numpy as np
from torch.utils.data import DataLoader, SubsetRandomSampler
import torch
from models import initial_model
from config import get_config


def train_one_epoch(model, loader, optimizer, scheduler, loss_function):
    model.train()
    for _, batch_data in enumerate(loader):
        optimizer.zero_grad()
        out = model(batch_data)
        loss = compute_loss(out, batch_data["label"], loss_function)
        loss.backward()

        optimizer.step()
        scheduler.step()


def test_one_epoch(model, loader, loss_function):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for _, batch_data in enumerate(loader):
            predictions.append(model(batch_data))
            targets.append(batch_data["label"])

    predictions = torch.cat(predictions, dim=0)
    targets = torch.cat(targets, dim=0)
    return compute_loss(predictions, targets, loss_function).item()


def train_model(
    train_loader,
    valid_loader,
    ckpt_dir,
    fold_idx,
    device,
):
    # Initialize training components
    model = initial_model(args).to(device)
    loss_function = get_loss_func(args)
    optimizer = optim.Adam(model.parameters(), args.lr, weight_decay=args.weight_decay)
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])
    print(f"Number of model parameters: {params}")

    total_steps = args.epoch * len(train_loader)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-6
    )

    # Load the pretrained model
    if args.load_pretrain_model:
        checkpoint_path = os.path.join(args.pretrain_model_dir, "model_0.pt")
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"Pretrained checkpoint does not exist: {checkpoint_path}"
            )
        load_model_state(checkpoint_path, model, device)

    # Initialize evaluation metrics
    best_param = {}
    best_param["test_epoch"] = 0
    best_param["test_MSE"] = float("inf")

    # Start training
    for epoch in range(args.epoch):
        best_param["epoch"] = epoch
        train_one_epoch(model, train_loader, optimizer, scheduler, loss_function)
        test_MSE = test_one_epoch(model, valid_loader, loss_function)

        if test_MSE < best_param["test_MSE"]:
            best_param["test_epoch"] = epoch
            best_param["test_MSE"] = test_MSE
            model.model_name = f"model_{fold_idx}"
            save_model_state(ckpt_dir, model)
            print(f"Epoch {epoch}: {best_param}")

        # Early stopping
        if epoch - best_param["test_epoch"] > 18:
            print(f"Early stopping at epoch {epoch}")
            break


def k_fold_cross_validation(model_save_dir, k=5):
    # Define training parameters
    device = args.device

    # Load data
    train_data = get_dataset(args)
    df = pd.read_csv(os.path.join(args.data_file_dir, args.data_file_name))

    # Define the model save path
    makedirs(model_save_dir)
    save_config(args, model_save_dir)

    split_seed = args.seed

    folds = get_scaffold_folds(df, k, seed=split_seed)

    for fold_idx in range(k):
        fold_seed = args.seed + fold_idx
        seed_everything(fold_seed)
        train_train_idx, train_valid_idx = get_scaffold_k_fold_data(folds, k, fold_idx)
        print(f"Validation indices (first 5): {train_valid_idx[:5]}")
        train_loader = DataLoader(
            train_data,
            batch_size=args.batch_size,
            sampler=SubsetRandomSampler(train_train_idx),
            collate_fn=train_data.batch_collate_fn,
        )
        valid_loader = DataLoader(
            train_data,
            batch_size=args.batch_size,
            sampler=train_valid_idx,
            collate_fn=train_data.batch_collate_fn,
        )
        train_model(train_loader, valid_loader, model_save_dir, fold_idx, device)


def pretrain_model(model_save_dir):
    makedirs(model_save_dir)
    save_config(args, model_save_dir)
    # Define training parameters
    device = args.device
    args.batch_size = 256

    # Load data
    df = pd.read_csv(os.path.join(args.data_file_dir, args.data_file_name))
    data = get_dataset(args)

    train_idxs, _, test_idxs = scaffold_split(df, 0, 0.1, seed=args.seed)
    print(f"Pretraining indices (first 100): {train_idxs[:100]}")

    # Define the model save path
    train_loader = DataLoader(
        data,
        batch_size=args.batch_size,
        sampler=SubsetRandomSampler(train_idxs),
        collate_fn=data.batch_collate_fn,
    )
    test_loader = DataLoader(
        data,
        batch_size=args.batch_size,
        sampler=test_idxs,
        collate_fn=data.batch_collate_fn,
    )
    train_model(train_loader, test_loader, model_save_dir, 0, device)


if __name__ == "__main__":
    model_name = "FunctionalGroupPKGraphGPS"
    args = get_config(model_name)
    args.coarse_grain_method = "functional_group"
    args.device = "cuda:0"
    args.dose_transform = "encoder"
    args.gnn_type = "gine"
    args.task_nums = len(args.target_columns)
    pretrain_dir = f"ckpts/pretrain"
    finetune_dir = f"ckpts/finetune"

    # ========== pretrain ==========
    args.load_pretrain_model = False
    args.pretrain_model_dir = None
    args.epoch = 300
    args.data_file_name = "pk_vivo_pretrain_data.csv"
    print(f"args: {args}")

    if not os.path.isfile(os.path.join(pretrain_dir, "model_0.pt")):
        seed_everything(args.seed)
        pretrain_model(pretrain_dir)
    else:
        print(
            f"Pretrained weights already exist; skipping pretraining: "
            f"{pretrain_dir}/model_0.pt"
        )

    # ========== finetune ==========
    args.load_pretrain_model = True
    args.pretrain_model_dir = pretrain_dir
    args.data_file_name = "pk_vivo_train_data.csv"
    args.epoch = 150
    print(f"args: {args}")
    seed_everything(args.seed)
    k_fold_cross_validation(finetune_dir, k=5)
