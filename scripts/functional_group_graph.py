"""Deterministic SMARTS-based functional-group coarse graining.

The partition is rebuilt when the dataset is constructed.  It deliberately
keeps the chemistry rule based and does not learn atom-to-motif assignments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem


@dataclass(frozen=True)
class MotifRule:
    name: str
    smarts: str
    type_id: int


_RULE_SPECS = (
    # Carbonyl- and nitrogen-containing groups.  Specific, multi-atom cores
    # precede their more general parent groups.
    ("guanidine", "[NX3,NX4+][CX3](=[NX2,NX3+])[NX3,NX4+]"),
    ("amidine", "[NX3,NX4+][CX3](=[NX2,NX3+])"),
    ("urea", "[NX3,NX4+][CX3](=O)[NX3,NX4+]"),
    ("thiourea", "[NX3,NX4+][CX3](=S)[NX3,NX4+]"),
    ("carbamate", "[NX3,NX4+][CX3](=O)[OX2]"),
    ("imide", "[CX3](=O)[NX3][CX3](=O)"),
    ("anhydride", "[CX3](=O)[OX2][CX3](=O)"),
    ("carbonate", "[OX2][CX3](=O)[OX2]"),
    ("acid_halide", "[CX3](=O)[F,Cl,Br,I]"),
    ("carboxylic_acid", "[CX3](=O)[OX2H1]"),
    ("carboxylate", "[CX3](=O)[O-]"),
    ("ester", "[CX3](=O)[OX2;H0]"),
    ("thioester", "[CX3](=O)[SX2;H0]"),
    ("amide", "[CX3](=O)[NX3,NX4+]"),
    ("aldehyde", "[CX3H1](=O)"),
    ("ketone", "[CX3;H0;$([CX3](=O)([#6])[#6])](=O)"),
    ("isocyanate", "[NX2]=[CX2]=[OX1]"),
    ("isothiocyanate", "[NX2]=[CX2]=[SX1]"),
    ("oxime", "[CX3]=[NX2][OX2H1,OX1-]"),
    ("hydrazone", "[CX3]=[NX2][NX3]"),
    ("imine", "[CX3]=[NX2,NX3+]"),
    ("azide", "[NX2]=[N+X2]=[N-X1]"),
    ("azo", "[NX2]=[NX2]"),
    ("nitro", "[N+X3](=O)[O-X1]"),
    ("nitroso", "[NX2]=[OX1]"),
    ("nitrile", "[CX2]#[NX1]"),
    ("quaternary_ammonium", "[N+;X4]"),
    ("primary_amine", "[N;H2;D1;$(N-[#6]);!$(N-C=[O,N,S])]"),
    (
        "secondary_amine",
        "[N;H1;D2;$(N(-[#6])-[#6]);!$(N-C=[O,N,S])]",
    ),
    (
        "tertiary_amine",
        "[N;H0;D3;$(N(-[#6])(-[#6])-[#6]);!$(N-C=[O,N,S])]",
    ),
    # Sulfur-containing groups.
    ("sulfonamide", "[SX4](=O)(=O)[NX3,NX4+]"),
    ("sulfonic_acid", "[SX4](=O)(=O)[OX2H1,O-]"),
    ("sulfonate_ester", "[SX4](=O)(=O)[OX2;H0]"),
    ("sulfone", "[SX4;$([SX4](=O)(=O)[#6])](=O)(=O)"),
    ("sulfoxide", "[SX3;$([SX3](=O)[#6])](=O)"),
    ("disulfide", "[SX2][SX2]"),
    ("thiol", "[SX2H1]"),
    ("thioether", "[SX2;H0;$([SX2]([#6])[#6])]"),
    # Phosphorus-, boron-, oxygen- and unsaturated-carbon groups.
    (
        "phosphonate",
        "[PX4;$([PX4](=O)([OX2,OX1-])([OX2,OX1-])[#6])](=O)([OX2,OX1-])[OX2,OX1-]",
    ),
    (
        "phosphate_ester",
        "[PX4](=O)([OX2;$([OX2]-[#6])])([OX2,OX1-])[OX2,OX1-]",
    ),
    (
        "phosphoric_acid",
        "[PX4](=O)([OX2H1,O-])([OX2H1,O-])[OX2H1,O-]",
    ),
    ("boronic_acid", "[BX3]([OX2H1,O-])[OX2H1,O-]"),
    ("peroxide", "[OX2][OX2]"),
    ("epoxide", "[OX2r3]1[CX4r3][CX4r3]1"),
    (
        "alkene",
        "[CX3;!$([CX3]=[O,N,S])]=[CX3;!$([CX3]=[O,N,S])]",
    ),
    ("alkyne", "[CX2]#[CX2]"),
    ("phenol", "[OX2H1;$([OX2H1]-[c])]"),
    ("alcohol", "[OX2H1;$([OX2H1]-[CX4])]"),
    ("ether", "[OX2;H0;$([OX2]([#6])[#6])]"),
    ("halogen", "[F,Cl,Br,I]"),
)

UNKNOWN_TYPE = 0
AROMATIC_RING_TYPE = 1
ALIPHATIC_RING_TYPE = 2
MOTIF_VOCAB_VERSION = "pk_motif_v1"
RULES = tuple(
    MotifRule(name, smarts, index + 3)
    for index, (name, smarts) in enumerate(_RULE_SPECS)
)
MOTIF_TYPE_NAMES = (
    "unknown",
    "aromatic_ring",
    "aliphatic_ring",
) + tuple(rule.name for rule in RULES)
MOTIF_VOCAB_SIZE = len(MOTIF_TYPE_NAMES)
_QUERIES = tuple((rule, Chem.MolFromSmarts(rule.smarts)) for rule in RULES)


def _ring_systems(mol: Chem.Mol) -> list[set[int]]:
    """Return fused/spiro/bridged ring systems as disjoint atom sets."""
    rings = [set(ring) for ring in mol.GetRingInfo().AtomRings()]
    systems: list[set[int]] = []
    for ring in rings:
        overlapping = [i for i, system in enumerate(systems) if ring & system]
        if not overlapping:
            systems.append(set(ring))
            continue
        merged = set(ring)
        for index in reversed(overlapping):
            merged.update(systems.pop(index))
        systems.append(merged)
    return systems


def _unassigned_components(mol: Chem.Mol, assigned: set[int]) -> list[set[int]]:
    components = []
    seen = set(assigned)
    for atom in mol.GetAtoms():
        start = atom.GetIdx()
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        component = set()
        while stack:
            current = stack.pop()
            component.add(current)
            for neighbour in mol.GetAtomWithIdx(current).GetNeighbors():
                index = neighbour.GetIdx()
                if index not in seen and index not in assigned:
                    seen.add(index)
                    stack.append(index)
        components.append(component)
    return components


def build_functional_group_graph(
    mol: Chem.Mol, bond_featurizer
) -> dict[str, np.ndarray | int]:
    """Partition ``mol`` and construct its motif meta-graph.

    Every atom belongs to exactly one motif.  A meta-edge is created for each
    molecular bond crossing two motifs, with the original bond feature kept on
    both directed copies.
    """
    motifs: list[tuple[set[int], int]] = []
    assigned: set[int] = set()

    for rule, query in _QUERIES:
        for match in mol.GetSubstructMatches(query, uniquify=True):
            atom_set = set(match)
            if not atom_set or atom_set & assigned:
                continue
            motifs.append((atom_set, rule.type_id))
            assigned.update(atom_set)

    for ring in _ring_systems(mol):
        available = ring - assigned
        if not available:
            continue
        ring_type = (
            AROMATIC_RING_TYPE
            if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in available)
            else ALIPHATIC_RING_TYPE
        )
        motifs.append((available, ring_type))
        assigned.update(available)

    motifs.extend(
        (component, UNKNOWN_TYPE) for component in _unassigned_components(mol, assigned)
    )
    motifs.sort(key=lambda item: min(item[0]))

    atom_to_motif = np.empty(mol.GetNumAtoms(), dtype=np.int64)
    motif_type = []
    for motif_index, (atom_set, type_id) in enumerate(motifs):
        atoms = sorted(atom_set)
        motif_type.append(type_id)
        atom_to_motif[atoms] = motif_index

    edge_index: list[list[int]] = [[], []]
    edge_attr = []
    for bond in mol.GetBonds():
        source = bond.GetBeginAtomIdx()
        target = bond.GetEndAtomIdx()
        source_motif = int(atom_to_motif[source])
        target_motif = int(atom_to_motif[target])
        if source_motif == target_motif:
            continue
        feature = np.asarray(bond_featurizer(bond), dtype=np.float32)
        edge_index[0].extend((source_motif, target_motif))
        edge_index[1].extend((target_motif, source_motif))
        edge_attr.extend((feature, feature))

    motif_edge_index = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    motif_edge_attr = (
        np.asarray(edge_attr, dtype=np.float32).reshape(-1, len(edge_attr[0]))
        if edge_attr
        else np.empty((0, len(bond_featurizer(None))), dtype=np.float32)
    )
    motif_rev_edge_index = np.arange(motif_edge_index.shape[1], dtype=np.int64)
    motif_rev_edge_index = motif_rev_edge_index.reshape(-1, 2)[:, ::-1].ravel()

    return {
        "atom_to_motif": atom_to_motif,
        "motif_type": np.asarray(motif_type, dtype=np.int64),
        "motif_edge_index": motif_edge_index,
        "motif_edge_attr": motif_edge_attr,
        "motif_rev_edge_index": motif_rev_edge_index,
        "num_motifs": len(motifs),
    }
