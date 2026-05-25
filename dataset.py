from torch_geometric.datasets import BitcoinOTC
from torch_geometric.transforms import Constant

import pandas as pd
import torch
from torch_geometric.data import Data
from datetime import datetime, timedelta
from torch_geometric_temporal import MontevideoBusDatasetLoader


def load_dataset(dataset:str, name:str):
    """
    Load the dataset as discrete-time temporal networks in PyG.
    """
    if dataset=='ppi':
        out = load_ppi(name)
    elif dataset=='grn':
        out = load_grn(name)

    return out['graphs']

from collections import defaultdict


def load_ppi(name):
    base_path = f"DPPIN/DPPIN-{name}"

    # ======================================================
    # 1. LOAD NODE FEATURES (AUTHOR MAPPING = SOURCE OF TRUTH)
    # ======================================================
    feat_path = f"{base_path}/Node_Features.txt"
    df_feat = pd.read_csv(feat_path, header=None)

    # columns:
    # 0 -> node_id
    # 1 -> protein name
    # 2.. -> features (T timestamp)

    node_ids = df_feat[0].astype(int).values
    protein_names = df_feat[1].astype(str).values

    protein_to_id = dict(zip(protein_names, node_ids))
    id_to_protein = dict(zip(node_ids, protein_names))

    num_nodes = len(node_ids)

    # dynamic features: [num_nodes, T]
    feat_values = torch.tensor(
        df_feat.iloc[:, 2:].values,
        dtype=torch.float
    )
    num_timesteps = feat_values.shape[1]

    # ======================================================
    # 2. LOAD EDGE LIST
    # ======================================================
    edge_path = f"{base_path}/Dynamic_PPIN.txt"
    df_edges = pd.read_csv(
        edge_path,
        header=None,
        names=["SRC", "DST", "T", "W"]
    )

    # forza i tipi (importantissimo)
    df_edges["SRC"] = df_edges["SRC"].astype(int)
    df_edges["DST"] = df_edges["DST"].astype(int)
    df_edges["T"]   = df_edges["T"].astype(int)
    df_edges["W"]   = df_edges["W"].astype(float)

    # ======================================================
    # 3. LOAD NODE LABELS (BINARY: coding vs non_coding)
    # ======================================================
    label_path = "DPPIN/Node_Labels.xlsx"
    df_labels = pd.read_excel(
        label_path,
        header=None,
        names=["PROTEIN", "LABEL"]
    )

    # -1 (missing)
    y = torch.full((num_nodes,), -1, dtype=torch.long)

    # coding
    coding_classes = {
        "ORF-V", "ORF-U", "ORF-DU",
        "ORF-DE", "ORF-M", "ORF"
    }

    # binary mapping
    label_to_id = {
        "non_coding": 0,
        "coding": 1
    }

    id_to_label = {0: "non_coding", 1: "coding"}

    # label assignment
    for _, row in df_labels.iterrows():
        protein = row["PROTEIN"]
        label = row["LABEL"]

        if pd.notna(label) and protein in protein_to_id:
            if str(label) in coding_classes:
                y[protein_to_id[protein]] = 1  # coding
            else:
                y[protein_to_id[protein]] = 0  # non_coding

    # ======================================================
    # 4. BUILD TEMPORAL SNAPSHOTS
    # ======================================================
    temporal_graphs = []

    for t in sorted(df_edges["T"].unique()):
        df_t = df_edges[df_edges["T"] == t]

        # edge_index: [2, E]
        edge_index = torch.tensor(
            df_t[["SRC", "DST"]].values.T,
            dtype=torch.long
        )

        # edge_attr: [E, 1]
        edge_attr = torch.tensor(
            df_t[["W"]].values,
            dtype=torch.float
        )

        # sanity check
        assert edge_index.size(1) == edge_attr.size(0), \
            f"Edge mismatch at t={t}"

        # features at time t → [num_nodes, 1]
        x_t = feat_values[:, t].unsqueeze(1)

        data = Data(
            edge_index=edge_index,
            edge_attr=edge_attr,
            x=x_t,
            y=y
        )
        data.timestamp = t

        temporal_graphs.append(data)

    # ======================================================
    # 5. RETURN
    # ======================================================
    return {
        "graphs": temporal_graphs,
        "num_nodes": num_nodes,
        "num_timesteps": num_timesteps,
        "protein_to_id": protein_to_id,
        "id_to_protein": id_to_protein,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
    }

import pandas as pd
import torch
from torch_geometric.data import Data


def load_grn(name):
    """
    Load a snapshot-based temporal GRN from CSV:
    columns: u,i,ts,label,feat

    Priority for edge weight:
    1) feat, if numeric
    2) label, if feat is not numeric
    3) raise error otherwise
    """

    base_path = f"GRN/{name}.csv"

    # ======================================================
    # 1. LOAD EDGE CSV
    # ======================================================
    df_edges = pd.read_csv(base_path)

    required_cols = {"u", "i", "ts", "label", "feat"}
    missing = required_cols - set(df_edges.columns)
    if missing:
        raise ValueError(f"Missing required columns in {base_path}: {missing}")

    df_edges = df_edges.rename(columns={
        "u": "SRC",
        "i": "DST",
        "ts": "T",
    })

    df_edges["SRC"] = df_edges["SRC"].astype(int)
    df_edges["DST"] = df_edges["DST"].astype(int)
    df_edges["T"] = df_edges["T"].astype(int)

    # ======================================================
    # 2. CHOOSE EDGE WEIGHT COLUMN
    # ======================================================
    feat_numeric = pd.to_numeric(df_edges["feat"], errors="coerce")
    label_numeric = pd.to_numeric(df_edges["label"], errors="coerce")

    if feat_numeric.notna().all():
        df_edges["W"] = feat_numeric.astype(float)
        weight_source = "feat"
    elif label_numeric.notna().all():
        df_edges["W"] = label_numeric.astype(float)
        weight_source = "label"
    else:
        n_feat_ok = int(feat_numeric.notna().sum())
        n_label_ok = int(label_numeric.notna().sum())
        raise ValueError(
            f"Neither 'feat' nor 'label' can be fully interpreted as numeric edge weights. "
            f"Valid numeric entries: feat={n_feat_ok}/{len(df_edges)}, "
            f"label={n_label_ok}/{len(df_edges)}"
        )

    print(f"[INFO] Using edge weights from column: {weight_source}")

    # ======================================================
    # 3. COMPUTE NUM NODES
    # ======================================================
    num_nodes = int(max(df_edges["SRC"].max(), df_edges["DST"].max()) + 1)

    # ======================================================
    # 4. RANDOM NODE FEATURES (static)
    # ======================================================
    x_random = torch.randn((num_nodes, 1), dtype=torch.float)

    # ======================================================
    # 5. BUILD TEMPORAL SNAPSHOTS
    # ======================================================
    temporal_graphs = []

    for t in sorted(df_edges["T"].unique()):
        df_t = df_edges[df_edges["T"] == t]

        edge_index = torch.tensor(
            df_t[["SRC", "DST"]].values.T,
            dtype=torch.long
        )

        edge_attr = torch.tensor(
            df_t[["W"]].values,
            dtype=torch.float
        )

        assert edge_index.size(1) == edge_attr.size(0), f"Edge mismatch at t={t}"

        data = Data(
            edge_index=edge_index,
            edge_attr=edge_attr,
            x=x_random
        )
        data.timestamp = int(t)

        temporal_graphs.append(data)

    # ======================================================
    # 6. RETURN
    # ======================================================
    return {
        "graphs": temporal_graphs,
        "num_nodes": num_nodes,
        "num_timesteps": len(temporal_graphs),
        "weight_source": weight_source,
    }