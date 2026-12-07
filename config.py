import argparse
from typing import List
import pandas as pd
from scripts.functional_group_graph import MOTIF_VOCAB_SIZE, MOTIF_VOCAB_VERSION


def get_config(model_name):
    parser = argparse.ArgumentParser()

    # basic
    parser.add_argument("--seed", type=int, default=595)

    # data
    parser.add_argument("--data_file_dir", type=str, default="data")
    parser.add_argument("--data_file_name", type=str, default="pk_vivo_data.csv")
    target_columns = (
        pd.read_csv("data/pk_vivo_external_test_data.csv").columns[2:].to_list()
    )
    parser.add_argument("--target_columns", type=List, default=target_columns)

    # train
    parser.add_argument("--load_pretrain_model", type=bool, default=False)
    parser.add_argument("--pretrain_model_dir", type=str, default="ckpts/pretrain")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epoch", type=int, default=150)
    parser.add_argument("--model_name", type=str, default=model_name)

    # model
    parser.add_argument(
        "--dose_transform",
        type=str,
        choices=["log10", "encoder"],
        default="encoder",
    )
    parser.add_argument("--dose_embedding_dim", type=int, default=16)
    parser.add_argument("--dose_hidden_dim", type=int, default=32)
    parser.add_argument("--atom_dim", type=int, default=72)
    parser.add_argument("--bond_dim", type=int, default=14)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--hidden_channels", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--rwse_walk_length", type=int, default=16)
    parser.add_argument("--rwse_hidden_channels", type=int, default=16)
    parser.add_argument(
        "--gnn_type",
        type=str,
        choices=["gine", "gcn", "gat"],
        default="gine",
    )
    parser.add_argument(
        "--coarse_grain_method",
        type=str,
        default="functional_group",
    )
    parser.add_argument(
        "--motif_vocab_size",
        type=int,
        default=MOTIF_VOCAB_SIZE,
    )
    parser.add_argument("--motif_type_embedding_dim", type=int, default=16)
    parser.add_argument("--motif_edge_dim", type=int, default=14)
    parser.add_argument("--motif_num_layers", type=int, default=3)
    parser.add_argument("--motif_heads", type=int, default=8)
    parser.add_argument("--motif_rwse_walk_length", type=int, default=8)
    parser.add_argument("--motif_rwse_hidden_channels", type=int, default=16)
    parser.add_argument("--predictor_num_layers", type=int, default=3)

    args = parser.parse_args(args=[])

    return args
