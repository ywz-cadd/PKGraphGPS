from __future__ import annotations

from typing import Optional, Mapping
import torch
from torch import Tensor, nn
from torch_geometric.nn import (
    GPSConv,
    GINEConv,
    GATConv,
    GCNConv,
)
from torch_geometric.utils import scatter, to_dense_batch
from models.dose import DoseTransform
import torch
from torch import Tensor
from torch_geometric.utils import to_dense_batch


def build_predictor(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    num_layers: int,
    dropout: float,
) -> nn.Sequential:
    if num_layers == 1:
        return nn.Sequential(nn.Linear(input_dim, output_dim))

    layers: list[nn.Module] = []
    current_dim = input_dim
    for _ in range(num_layers - 1):
        layers.extend(
            [
                nn.Linear(current_dim, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
        )
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)


class GPSStack(nn.Module):
    """A reusable GraphGPS stack for either atoms or motifs."""

    def __init__(
        self,
        channels: int,
        edge_dim: int,
        num_layers: int,
        heads: int,
        dropout: float,
        gnn_type: str,
        norm: str,
    ) -> None:
        super().__init__()
        self.gnn_type = gnn_type
        layers = []
        for _ in range(num_layers):
            if gnn_type == "gine":
                local_conv = GINEConv(
                    nn.Sequential(
                        nn.Linear(channels, channels),
                        nn.ReLU(),
                        nn.Linear(channels, channels),
                    ),
                    edge_dim=edge_dim,
                )
            elif gnn_type == "gat":
                local_conv = GATConv(channels, channels)
            elif gnn_type == "gcn":
                local_conv = GCNConv(channels, channels)
            else:
                raise AssertionError(f"{gnn_type} not exist!")
            layers.append(
                GPSConv(
                    channels=channels,
                    conv=local_conv,
                    heads=heads,
                    dropout=dropout,
                    attn_type="multihead",
                    norm=norm,
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
    ) -> Tensor:
        for layer in self.layers:
            if self.gnn_type in ["gat", "gine"]:
                x = layer(
                    x=x,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    batch=batch,
                )
            else:
                x = layer(
                    x=x,
                    edge_index=edge_index,
                    batch=batch,
                )
        return x


class ContributionReadout(nn.Module):
    """Graph-level self and attention-interaction contribution readout."""

    def __init__(
        self,
        hidden_channels: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.self_contribution = nn.Linear(hidden_channels, hidden_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        batch: Tensor,
    ) -> tuple[Tensor, Tensor]:
        dense_x, mask = to_dense_batch(x, batch)

        # self contribution
        individual = self.self_contribution(dense_x)
        readout = torch.sigmoid(dense_x) * torch.tanh(individual)
        readout = readout * mask.unsqueeze(-1)

        graph_readout = readout.sum(dim=1)
        return graph_readout, torch.tanh(individual)


class FunctionalGroupPKGraphGPS(nn.Module):
    """H4: atom/motif GraphGPS with four contribution-attention paths."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        edge_dim: int,
        num_layers: int,
        heads: int,
        dropout: float,
        gnn_type: str,
        rwse_walk_length: int,
        rwse_hidden_channels: int,
        motif_vocab_size: int,
        motif_type_embedding_dim: int,
        motif_edge_dim: int,
        motif_num_layers: int,
        motif_heads: int,
        motif_rwse_walk_length: int,
        motif_rwse_hidden_channels: int,
        predictor_hidden_dim: int,
        predictor_num_layers: int,
        dose_transform: str,
        dose_embedding_dim: int,
        dose_hidden_dim: int,
    ) -> None:
        super().__init__()
        self.atom_encoder = nn.Linear(
            in_channels, hidden_channels - rwse_hidden_channels
        )
        self.atom_rwse_norm = nn.BatchNorm1d(rwse_walk_length)
        self.atom_rwse_encoder = nn.Linear(rwse_walk_length, rwse_hidden_channels)
        self.atom_gps = GPSStack(
            channels=hidden_channels,
            edge_dim=edge_dim,
            num_layers=num_layers,
            heads=heads,
            dropout=dropout,
            gnn_type=gnn_type,
            norm="batch_norm",
        )
        self.motif_type_embedding = nn.Embedding(
            motif_vocab_size, motif_type_embedding_dim
        )
        self.motif_encoder = nn.Linear(
            motif_type_embedding_dim + hidden_channels,
            hidden_channels - motif_rwse_hidden_channels,
        )
        self.motif_rwse_norm = nn.BatchNorm1d(motif_rwse_walk_length)
        self.motif_rwse_encoder = nn.Linear(
            motif_rwse_walk_length, motif_rwse_hidden_channels
        )
        self.motif_gps = GPSStack(
            channels=hidden_channels,
            edge_dim=motif_edge_dim,
            num_layers=motif_num_layers,
            heads=motif_heads,
            dropout=dropout,
            gnn_type=gnn_type,
            norm="batch_norm",
        )

        self.atom_readout = ContributionReadout(hidden_channels, dropout)
        self.motif_readout = ContributionReadout(hidden_channels, dropout)
        self.dose_transform = DoseTransform(
            mode=dose_transform,
            embedding_dim=dose_embedding_dim,
            hidden_dim=dose_hidden_dim,
            dropout=dropout,
        )
        self.predictor = build_predictor(
            input_dim=2 * hidden_channels + self.dose_transform.output_dim,
            hidden_dim=predictor_hidden_dim,
            output_dim=out_channels,
            num_layers=predictor_num_layers,
            dropout=dropout,
        )

    def encode_nodes(self, graph) -> tuple[Tensor, Tensor]:
        atom_x = torch.cat(
            (
                self.atom_encoder(graph.V),
                self.atom_rwse_encoder(self.atom_rwse_norm(graph.random_walk_pe)),
            ),
            dim=-1,
        )
        atom_x = self.atom_gps(
            atom_x,
            graph.edge_index,
            graph.E,
            graph.batch,
        )

        num_motifs = graph.motif_type.numel()
        motif_sum = scatter(
            atom_x,
            graph.atom_to_motif,
            dim=0,
            dim_size=num_motifs,
            reduce="sum",
        )
        motif_x = self.motif_encoder(
            torch.cat(
                (
                    self.motif_type_embedding(graph.motif_type),
                    motif_sum,
                ),
                dim=-1,
            )
        )
        motif_x = torch.cat(
            (
                motif_x,
                self.motif_rwse_encoder(
                    self.motif_rwse_norm(graph.motif_random_walk_pe)
                ),
            ),
            dim=-1,
        )
        motif_x = self.motif_gps(
            motif_x,
            graph.motif_edge_index,
            graph.motif_E,
            graph.motif_type_batch,
        )
        return atom_x, motif_x

    def encode_graph(
        self, graph, return_attention: bool = False
    ) -> tuple[Tensor, Optional[dict[str, dict[str, Tensor]]]]:
        atom_x, motif_x = self.encode_nodes(graph)
        atom_embedding, atom_attention = self.atom_readout(atom_x, graph.batch)
        motif_embedding, motif_attention = self.motif_readout(
            motif_x, graph.motif_type_batch
        )
        structure = torch.cat((atom_embedding, motif_embedding), dim=-1)
        attention = (
            {"atom": atom_attention, "motif": motif_attention}
            if return_attention
            else None
        )
        return structure, attention

    def forward(
        self,
        batch_data: Mapping[str, object],
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, dict[str, Tensor]]]:
        structure, attention = self.encode_graph(
            batch_data["graph"], return_attention=return_attention
        )
        dose = self.dose_transform(batch_data["dose"])
        prediction = self.predictor(torch.cat((structure, dose), dim=-1))
        if return_attention:
            return prediction, attention
        return prediction
