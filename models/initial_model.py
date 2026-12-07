from models.pkgraphgps import FunctionalGroupPKGraphGPS


def initial_model(args):

    model = FunctionalGroupPKGraphGPS(
        in_channels=args.atom_dim,
        hidden_channels=args.hidden_channels,
        out_channels=args.task_nums,
        edge_dim=args.bond_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        dropout=args.dropout,
        gnn_type=args.gnn_type,
        rwse_walk_length=args.rwse_walk_length,
        rwse_hidden_channels=args.rwse_hidden_channels,
        motif_vocab_size=args.motif_vocab_size,
        motif_type_embedding_dim=args.motif_type_embedding_dim,
        motif_edge_dim=args.motif_edge_dim,
        motif_num_layers=args.motif_num_layers,
        motif_heads=args.motif_heads,
        motif_rwse_walk_length=args.motif_rwse_walk_length,
        motif_rwse_hidden_channels=args.motif_rwse_hidden_channels,
        predictor_hidden_dim=args.hidden_channels * 2,
        predictor_num_layers=args.predictor_num_layers,
        dose_transform=args.dose_transform,
        dose_embedding_dim=args.dose_embedding_dim,
        dose_hidden_dim=args.dose_hidden_dim,
    )

    print(f"Successfully initialized {args.model_name}")
    return model
