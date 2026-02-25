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

import pandas as pd
import torch
from torch_geometric.data import Data
from collections import defaultdict

def load_montevideobus():
    dataset = MontevideoBusDatasetLoader().get_dataset()
    data_list = []
    for snap in dataset:
        data_list.append(snap)
        
    threshold = 1e-3  # to be adjusted eventually

    # Transform and overwrite y with class labels
    for t in range(len(data_list) - 1):
        y_now = data_list[t].y
        y_next = data_list[t + 1].y

        delta = y_next - y_now

        # Assign class: 2 (increase), 1 (decrease), 0 (same)
        labels = torch.where(
            delta > threshold, torch.tensor(2, device=delta.device),
            torch.where(delta < -threshold, torch.tensor(1, device=delta.device), torch.tensor(0, device=delta.device))
        )

        # Overwrite y with classification labels
        data_list[t].y = labels.long()
    return data_list

import pandas as pd
import torch
from torch_geometric.data import Data
from collections import defaultdict


import pandas as pd
import torch
from torch_geometric.data import Data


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

    - u   -> source node id
    - i   -> destination node id
    - ts  -> timestamp
    - label -> ignored
    - feat  -> edge feature
    """

    base_path = f"GRN/{name}.csv"

    # ======================================================
    # 1. LOAD EDGE CSV
    # ======================================================
    df_edges = pd.read_csv(base_path)

    # rename
    df_edges = df_edges.rename(columns={
        "u": "SRC",
        "i": "DST",
        "ts": "T",
        "feat": "W"
    })


    df_edges["SRC"] = df_edges["SRC"].astype(int)
    df_edges["DST"] = df_edges["DST"].astype(int)
    df_edges["T"]   = df_edges["T"].astype(int)
    df_edges["W"]   = df_edges["W"].astype(float)

    # ======================================================
    # 2. COMPUTE NUM NODES
    # ======================================================
    num_nodes = int(
        max(df_edges["SRC"].max(), df_edges["DST"].max()) + 1
    )

    # ======================================================
    # 3. RANDOM NODE FEATURES (static)
    # ======================================================
    # 1 feature per nodo per omogeneità con PPI
    x_random = torch.randn((num_nodes, 1), dtype=torch.float)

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

        data = Data(
            edge_index=edge_index,
            edge_attr=edge_attr,
            x=x_random  # static random features
        )
        data.timestamp = t

        temporal_graphs.append(data)

    # ======================================================
    # 5. RETURN (same structure as load_ppi)
    # ======================================================
    return {
        "graphs": temporal_graphs,
        "num_nodes": num_nodes,
        "num_timesteps": len(temporal_graphs),
    }


def load_reddit_title():
    # File path
    file_path = "dataset/roland_public_data/reddit-title.tsv"
    
    # Read the CSV file
    df = pd.read_csv(file_path, sep='\\t', header=0)  # Assuming tab-separated file
    
    # Convert SOURCE_SUBREDDIT and TARGET_SUBREDDIT to integer IDs
    df['SOURCE_ID'] = df['SOURCE_SUBREDDIT'].astype('category').cat.codes
    df['TARGET_ID'] = df['TARGET_SUBREDDIT'].astype('category').cat.codes

    
    # Convert TIMESTAMP to datetime
    df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'], format='%Y-%m-%d %H:%M:%S', errors='raise')

    
    # Determine the range of weeks
    start_time = df['TIMESTAMP'].min()
    end_time = df['TIMESTAMP'].max()
    
    # Create weekly bins
    weeks = []
    current_time = start_time
    while current_time <= end_time:
        weeks.append((current_time, current_time + timedelta(weeks=1)))
        current_time += timedelta(weeks=1)
    
    # List to store Data objects for each week
    temporal_graphs = []
    
    # Create weekly snapshots
    for start, end in weeks:
        # Filter edges for the current week
        weekly_edges = df[(df['TIMESTAMP'] >= start) & (df['TIMESTAMP'] < end)]
    
        # Extract edge indices
        edge_index = torch.tensor(weekly_edges[['SOURCE_ID', 'TARGET_ID']].values.T, dtype=torch.long)
    
        # Extract edge attributes (if needed)
        edge_attr = torch.tensor(weekly_edges['LINK_SENTIMENT'].values, dtype=torch.float).unsqueeze(1)
    
        # Create a PyTorch Geometric Data object
        data = Data(edge_index=edge_index, edge_attr=edge_attr)
    
        # Add node properties if needed
        # For example, set x to a tensor of zeros for each node (if no other node features are provided)
        num_nodes = max(edge_index.max().item() + 1, df['SOURCE_ID'].max() + 1, df['TARGET_ID'].max() + 1)
        data.x = torch.randn((num_nodes, 1))  # Example node feature placeholder
    
        temporal_graphs.append(data)
    
    return temporal_graphs

def load_college_msg():
    # File path
    file_path = "dataset/roland_public_data/CollegeMsg.txt"
    
    # Read the space-separated file with no header
    df = pd.read_csv(file_path, sep=' ', header=None, names=['SOURCE', 'TARGET', 'TIMESTAMP'])
    
    # Convert SOURCE and TARGET to integer IDs (if they are not already integers)
    df['SOURCE_ID'] = df['SOURCE'].astype('category').cat.codes
    df['TARGET_ID'] = df['TARGET'].astype('category').cat.codes
    
    # Convert TIMESTAMP to datetime
    df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'], unit='s', errors='raise')  # Assuming timestamp is in seconds
    
    # Determine the range of weeks
    start_time = df['TIMESTAMP'].min()
    end_time = df['TIMESTAMP'].max()
    
    # Fix: Align end_time to the start of the next week to include all remaining data
    end_time = start_time + timedelta(weeks=((end_time - start_time).days // 7) + 1)
    
    # Create weekly bins
    weeks = []
    current_time = start_time
    while current_time < end_time:  # Ensure no weeks are skipped
        weeks.append((current_time, current_time + timedelta(weeks=1)))
        current_time += timedelta(weeks=1)
    
    # List to store Data objects for each week
    temporal_graphs = []
    
    # Create weekly snapshots
    for start, end in weeks:
        # Filter edges for the current week
        weekly_edges = df[(df['TIMESTAMP'] >= start) & (df['TIMESTAMP'] < end)]
        
        if weekly_edges.empty:  # Skip weeks with no data
            continue
    
        # Extract edge indices
        edge_index = torch.tensor(weekly_edges[['SOURCE_ID', 'TARGET_ID']].values.T, dtype=torch.long)
    
        # If there are edge attributes, define them (no additional attributes in this dataset)
        edge_attr = torch.ones(edge_index.shape[1], 1, dtype=torch.float)  # Placeholder attribute (e.g., weight of 1)
    
        # Create a PyTorch Geometric Data object
        data = Data(edge_index=edge_index, edge_attr=edge_attr)
    
        # Add node properties if needed
        num_nodes = max(edge_index.max().item() + 1, df['SOURCE_ID'].max() + 1, df['TARGET_ID'].max() + 1)
        data.x = torch.randn((num_nodes, 1))  # Example node feature placeholder
    
        temporal_graphs.append(data)
    
    return temporal_graphs

def load_enron():
    # File path
    file_path = "dataset/enron/out.enron"
    
    # Read the space-separated file, skip the first row
    df = pd.read_csv(file_path, sep=' ', header=None, skiprows=1, usecols=[0, 1, 3], names=['SOURCE', 'TARGET', 'TIMESTAMP'])
    
    # Convert SOURCE and TARGET to integer IDs (if they are not already integers)
    df['SOURCE_ID'] = df['SOURCE'].astype('category').cat.codes
    df['TARGET_ID'] = df['TARGET'].astype('category').cat.codes
    
    # Convert TIMESTAMP to datetime
    df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'], unit='s', errors='raise')  # Assuming timestamp is in seconds
    
    # Determine the range of weeks
    start_time = df['TIMESTAMP'].min()
    end_time = df['TIMESTAMP'].max()
    
    # Align end_time to the start of the next full week
    end_time = start_time + timedelta(weeks=((end_time - start_time).days // 7) + 1)
    
    # Create weekly bins
    weeks = []
    current_time = start_time
    while current_time < end_time:  # Ensure no weeks are skipped
        weeks.append((current_time, current_time + timedelta(weeks=1)))
        current_time += timedelta(weeks=1)
    
    # List to store Data objects for each week
    temporal_graphs = []
    
    # Create weekly snapshots
    for start, end in weeks:
        # Filter edges for the current week
        weekly_edges = df[(df['TIMESTAMP'] >= start) & (df['TIMESTAMP'] < end)]
        
        if weekly_edges.empty:  # Skip weeks with no data
            continue
    
        # Extract edge indices
        edge_index = torch.tensor(weekly_edges[['SOURCE_ID', 'TARGET_ID']].values.T, dtype=torch.long)
    
        # If there are edge attributes, define them (no additional attributes in this dataset)
        edge_attr = torch.ones(edge_index.shape[1], 1, dtype=torch.float)  # Placeholder attribute (e.g., weight of 1)
    
        # Create a PyTorch Geometric Data object
        data = Data(edge_index=edge_index, edge_attr=edge_attr)
    
        # Add node properties if needed
        num_nodes = max(edge_index.max().item() + 1, df['SOURCE_ID'].max() + 1, df['TARGET_ID'].max() + 1)
        data.x = torch.randn((num_nodes, 1))  # Example node feature placeholder
    
        temporal_graphs.append(data)
    
    # Output: a list of weekly PyTorch Geometric Data objects
    print(f"Generated {len(temporal_graphs)} weekly snapshots.")
    
    return temporal_graphs

import pandas as pd
import torch
from torch_geometric.data import Data
from datetime import datetime, timedelta

def load_email_eu():
    # File path
    file_path = "dataset/email-eu/email-Eu.txt"
    
    # Read the space-separated file, skip the first row
    df = pd.read_csv(file_path, sep=' ', header=None, usecols=[0, 1, 2], names=['SOURCE', 'TARGET', 'TIMESTAMP'])
    
    # Convert SOURCE and TARGET to integer IDs (if they are not already integers)
    df['SOURCE_ID'] = df['SOURCE'].astype('category').cat.codes
    df['TARGET_ID'] = df['TARGET'].astype('category').cat.codes
    
    # Convert TIMESTAMP to datetime
    df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'], unit='s', errors='raise')  # Assuming timestamp is in seconds
    
    # Determine the range of days
    start_time = df['TIMESTAMP'].min()
    end_time = df['TIMESTAMP'].max()
    
    # Align end_time to the start of the next full day
    end_time = start_time + timedelta(days=(end_time - start_time).days + 1)
    
    # Create daily bins
    days = []
    current_time = start_time
    while current_time < end_time:  # Ensure no days are skipped
        days.append((current_time, current_time + timedelta(days=1)))
        current_time += timedelta(days=1)
    
    # List to store Data objects for each day
    temporal_graphs = []
    
    # Create daily snapshots
    for start, end in days:
        # Filter edges for the current day
        daily_edges = df[(df['TIMESTAMP'] >= start) & (df['TIMESTAMP'] < end)]
        
        if daily_edges.empty:  # Skip days with no data
            continue
    
        # Extract edge indices
        edge_index = torch.tensor(daily_edges[['SOURCE_ID', 'TARGET_ID']].values.T, dtype=torch.long)
    
        # If there are edge attributes, define them (no additional attributes in this dataset)
        edge_attr = torch.ones(edge_index.shape[1], 1, dtype=torch.float)  # Placeholder attribute (e.g., weight of 1)
    
        # Create a PyTorch Geometric Data object
        data = Data(edge_index=edge_index, edge_attr=edge_attr)
    
        # Add node properties if needed
        num_nodes = max(edge_index.max().item() + 1, df['SOURCE_ID'].max() + 1, df['TARGET_ID'].max() + 1)
        data.x = torch.randn((num_nodes, 1))  # Example node feature placeholder
    
        temporal_graphs.append(data)
    
    # Output: a list of daily PyTorch Geometric Data objects
    print(f"Generated {len(temporal_graphs)} daily snapshots.")
    
    return temporal_graphs

import pandas as pd
import torch
from torch_geometric.data import Data
from datetime import timedelta

def load_askubuntu():
    # File path
    file_path = "dataset/askubuntu/sx-askubuntu-a2q.txt"

    # Read the space-separated file with no header
    df = pd.read_csv(file_path, sep=' ', header=None, names=['SOURCE', 'TARGET', 'TIMESTAMP'])

    # Convert SOURCE and TARGET to integer IDs (if they are not already integers)
    df['SOURCE_ID'] = df['SOURCE'].astype('category').cat.codes
    df['TARGET_ID'] = df['TARGET'].astype('category').cat.codes

    # Convert TIMESTAMP to datetime
    df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'], unit='s', errors='raise')  # Assuming timestamp is in seconds

    # Determine the range of days
    start_time = df['TIMESTAMP'].min()
    end_time = df['TIMESTAMP'].max()

    # Fix: Align end_time to the start of the next day to include all remaining data
    end_time = start_time + timedelta(days=((end_time - start_time).days + 1))

    # Create daily bins
    days = []
    current_time = start_time
    while current_time < end_time:  # Ensure no days are skipped
        days.append((current_time, current_time + timedelta(days=1)))
        current_time += timedelta(days=1)

    # List to store Data objects for each day
    temporal_graphs = []

    # Create daily snapshots
    for start, end in days:
        # Filter edges for the current day
        daily_edges = df[(df['TIMESTAMP'] >= start) & (df['TIMESTAMP'] < end)]

        if daily_edges.empty:  # Skip days with no data
            continue

        # Extract edge indices
        edge_index = torch.tensor(daily_edges[['SOURCE_ID', 'TARGET_ID']].values.T, dtype=torch.long)

        # If there are edge attributes, define them (no additional attributes in this dataset)
        edge_attr = torch.ones(edge_index.shape[1], 1, dtype=torch.float)  # Placeholder attribute (e.g., weight of 1)

        # Create a PyTorch Geometric Data object
        data = Data(edge_index=edge_index, edge_attr=edge_attr)

        # Add node properties if needed
        num_nodes = max(edge_index.max().item() + 1, df['SOURCE_ID'].max() + 1, df['TARGET_ID'].max() + 1)
        data.x = torch.randn((num_nodes, 1))  # Example node feature placeholder

        temporal_graphs.append(data)

    print(f"Generated {len(temporal_graphs)} daily snapshots.")
    
    return temporal_graphs