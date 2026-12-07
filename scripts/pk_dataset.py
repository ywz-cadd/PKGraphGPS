from pathlib import Path
from torch.utils.data import Dataset
from chemprop.featurizers.atom import MultiHotAtomFeaturizer
from chemprop.featurizers.bond import MultiHotBondFeaturizer
from torch_geometric.data import Batch, Data, InMemoryDataset
from torch_geometric.transforms import AddRandomWalkPE
from chemprop.utils import make_mol
import numpy as np
import torch
import pandas as pd
from tqdm import tqdm

from scripts.functional_group_graph import (
    build_functional_group_graph,
)

ATOM_DIM, BOND_DIM = 72, 14


def get_dataset(args, row_indices=None):
    """Build the model dataset, optionally selecting CSV rows before graph featurization."""

    if args.model_name in {"FunctionalGroupPKGraphGPS"}:

        return GNNDataset(
            file_dir=args.data_file_dir,
            file_name=args.data_file_name,
            target_columns=args.target_columns,
            device=args.device,
            rwse_walk_length=args.rwse_walk_length,
            use_functional_group_graph=True,
            coarse_grain_method=args.coarse_grain_method,
            motif_rwse_walk_length=args.motif_rwse_walk_length,
            row_indices=row_indices,
        )
    else:
        raise ValueError(f"{args.model_name} doesn't exist")


class MolGraphData(Data):
    """PyG atom/motif graph with explicit batching offsets."""

    def __inc__(self, key, value, *args, **kwargs):
        if key == "rev_edge_index":
            return self.E.size(0)
        if key in {"atom_to_motif", "motif_edge_index"}:
            return int(self.num_motifs)
        if key == "motif_rev_edge_index":
            return self.motif_E.size(0)
        return super().__inc__(key, value, *args, **kwargs)


class GNNDataset(Dataset):
    def __init__(
        self,
        file_dir,
        file_name,
        target_columns,
        device,
        rwse_walk_length=0,
        use_functional_group_graph=False,
        motif_rwse_walk_length=0,
        row_indices=None,
        coarse_grain_method="functional_group",
    ):
        self.device = device
        self.rwse_walk_length = rwse_walk_length
        self.use_functional_group_graph = use_functional_group_graph
        self.coarse_grain_method = coarse_grain_method
        self.motif_rwse_walk_length = motif_rwse_walk_length
        self.atom_featurizer = MultiHotAtomFeaturizer.v2()
        self.bond_featurizer = MultiHotBondFeaturizer()

        data_path = Path(file_dir) / file_name

        print(f"Reading {data_path}")
        df = pd.read_csv(data_path)
        if row_indices is not None:
            df = df.iloc[row_indices].reset_index(drop=True)
        self.graph_list = [
            self.graph_from_smiles(smiles)
            for smiles in tqdm(df["SMILES"].values, desc="Generating Mol Graph Data")
        ]
        self.dose_list, self.label_list = self._build_values(df, target_columns)

    @staticmethod
    def _build_values(df, target_columns):
        dose_values = df["Dose[mg/kg]"].to_numpy(dtype=np.float32)
        if not np.all(np.isfinite(dose_values)):
            raise ValueError("Dose[mg/kg] contains non-finite values.")
        if np.any(dose_values <= 0):
            raise ValueError("Dose[mg/kg] must be positive.")

        model_dose = np.log10(dose_values)
        dose_list = torch.tensor(model_dose, dtype=torch.float32).view(-1, 1)
        label_list = torch.tensor(df[target_columns].values, dtype=torch.float32)
        return dose_list, label_list

    def graph_from_smiles(self, smiles):
        smiles = str(smiles)
        mol = make_mol(smiles)
        n_bonds = mol.GetNumBonds()

        V = np.array([self.atom_featurizer(a) for a in mol.GetAtoms()], dtype=np.single)

        E = np.empty((2 * n_bonds, BOND_DIM))
        edge_index = [[], []]

        i = 0
        for bond in mol.GetBonds():
            x_e = self.bond_featurizer(bond)
            E[i : i + 2] = x_e
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            edge_index[0].extend([u, v])
            edge_index[1].extend([v, u])
            i += 2

        rev_edge_index = np.arange(len(E)).reshape(-1, 2)[:, ::-1].ravel()
        # Keep an explicit ``[2, 0]`` shape for molecules without bonds; this
        # lets PyG batch them together and keeps all three external models
        # robust on salts/single-atom compounds.
        edge_index = np.asarray(edge_index, dtype=int).reshape(2, -1)
        edge_index = torch.LongTensor(edge_index)
        data = MolGraphData(
            V=torch.tensor(V, dtype=torch.float32),
            edge_index=edge_index,
            E=torch.tensor(E, dtype=torch.float32),
            rev_edge_index=torch.LongTensor(rev_edge_index),
            smi=smiles,
        )
        data.num_nodes = data.V.size(0)
        if self.rwse_walk_length > 0:
            data = AddRandomWalkPE(
                walk_length=self.rwse_walk_length,
                attr_name="random_walk_pe",
            )(data)

        if self.use_functional_group_graph:
            motif_graph = build_functional_group_graph(mol, self.bond_featurizer)
            data.atom_to_motif = torch.from_numpy(motif_graph["atom_to_motif"])
            data.motif_type = torch.from_numpy(motif_graph["motif_type"])
            data.motif_edge_index = torch.from_numpy(motif_graph["motif_edge_index"])
            data.motif_E = torch.from_numpy(motif_graph["motif_edge_attr"])
            data.motif_rev_edge_index = torch.from_numpy(
                motif_graph["motif_rev_edge_index"]
            )
            data.num_motifs = motif_graph["num_motifs"]

            motif_data = Data(
                edge_index=data.motif_edge_index,
                num_nodes=data.num_motifs,
            )
            motif_data = AddRandomWalkPE(
                walk_length=self.motif_rwse_walk_length,
                attr_name="motif_random_walk_pe",
            )(motif_data)
            data.motif_random_walk_pe = motif_data.motif_random_walk_pe
        return data

    def __len__(self):
        return len(self.graph_list)

    def __getitem__(self, idx):
        return self.graph_list[idx], self.dose_list[idx], self.label_list[idx]

    def batch_collate_fn(self, batch_data):
        device = self.device
        batch_graph, batch_dose, batch_label = zip(*batch_data)
        follow_batch = ["motif_type"] if self.use_functional_group_graph else None
        return {
            "graph": Batch.from_data_list(batch_graph, follow_batch=follow_batch).to(
                device
            ),
            "dose": torch.stack(batch_dose).to(device),
            "label": torch.stack(batch_label).to(device),
        }
