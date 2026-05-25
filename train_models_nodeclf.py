from torch_geometric.utils import negative_sampling
from torch_geometric.transforms import RandomLinkSplit, RandomNodeSplit
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, precision_score, recall_score
import torch_geometric

from dataset import load_dataset
from models_nodeclf import load_model_node, dataset_dim

import torch
import copy

import numpy as np
import random

dataset_split_point = {
    'bitcoinotc': {
        'train_split': 95,
        'val_split': 95+14,
        'test_split': 95+14+28
    },
    'reddit-title':{
        'train_split': 122,
        'val_split': 122+18,
        'test_split': 122+18+34
    },
    'email-eu':{
        'train_split': 361,
        'val_split': 361+52,
        'test_split': 361+52+104
    },
    'ppi':{
        'train_split': 23,
        'val_split': 23+1,
        'test_split': 23+1+1
    },
    'grn':{
        'train_split': 24,
        'val_split': 24+4,
        'test_split': 24+5+8
    },
    'montevideobus':{
        'train_split': 518,
        'val_split': 518+74,
        'test_split': 518+74+128
    }
}

def train_val_test_split(dataset, dataset_str):
    train_split = dataset_split_point[dataset_str]['train_split']
    val_split = dataset_split_point[dataset_str]['val_split']
    test_split = dataset_split_point[dataset_str]['test_split']

    train_data = dataset[:train_split]
    val_data = dataset[train_split:val_split]
    test_data = dataset[val_split:test_split]

    return train_data, val_data, test_data

epochs = {
    'bitcoinotc': 500,
    'reddit-title': 500,
    'email-eu': 1000,
    'ppi': 50,
    'montevideobus': 1000,
    'grn': 100
}

lrs = {
    'bitcoinotc': 0.01,
    'reddit-title': 0.085,
    'email-eu': 1e-3,
    'ppi': 0.01,
    'grn': 0.01,
    'montevideobus': 0.01
}

import torch
from torch_geometric.utils import negative_sampling
import random

import copy
import torch
from torch_geometric.transforms import RandomNodeSplit

def build_snapshot_split_future_node_regression(
    snapshots,
    dataset,
    dataset_str,
    i,
    target_feat_idx: int,
    train_ratio: float = 0.75,
    val_ratio: float = 0.0,
    keep_target_2d: bool = True,
):
    """
    Future node regression on temporal graphs.

    Input  (time t=i):     snapshot.x and snapshot.edge_index
    Target (time t=i+1):   a single future node feature from snapshots[i+1].x[:, target_feat_idx]

    Key points:
    - Uses ONLY current edges (edge_index at time i) to avoid structural leakage ("cheating").
    - Stores the regression target in `.x_future` (does NOT overwrite `.y`, which may already exist).
    - Performs a node-level split by creating boolean masks:
      train_mask / val_mask / test_mask.
    """

    # -------------------------
    # Input snapshot (t = i)
    # -------------------------
    snapshot = copy.deepcopy(snapshots[i])

    if snapshot.x is None:
        # Fallback: constant features (for regression, real features are strongly recommended)
        snapshot.x = torch.ones(snapshot.num_nodes, 1)

    # -------------------------
    # Future snapshot (t = i+1) used only to build the target tensor
    # -------------------------
    if i != (len(snapshots) - 1):
        future = copy.deepcopy(snapshots[i + 1])
    else:
        # Fallback similar to your original code (only if you actually rely on this branch)
        future = dataset[
            dataset_split_point[dataset_str]["train_split"]
        ]

    if future.x is None:
        raise ValueError("future.x is None: cannot build the future regression target (x_future).")

    # Assumption: node indexing is consistent across snapshots
    if future.num_nodes != snapshot.num_nodes:
        raise ValueError(
            f"num_nodes mismatch: snapshot at i has {snapshot.num_nodes}, "
            f"snapshot at i+1 has {future.num_nodes}. "
            "You need a stable node_id->index mapping to align targets."
        )

    if not (0 <= target_feat_idx < future.x.size(-1)):
        raise ValueError(
            f"target_feat_idx={target_feat_idx} out of range: future.x has {future.x.size(-1)} features."
        )

    # Target: one feature per node at time i+1
    x_future = future.x[:, target_feat_idx]
    if keep_target_2d:
        # Common shape for regression heads: [num_nodes, 1]
        x_future = x_future.view(-1, 1)

    # IMPORTANT: do not overwrite snapshot.y (it may already contain node labels)
    snapshot.x_future = x_future

    # -------------------------
    # Node-level split (train/val/test masks)
    # -------------------------
    num_test = max(0.0, 1.0 - train_ratio - val_ratio)

    splitter = RandomNodeSplit(
        split="train_rest",
        num_splits=1,
        # num_train_per_class is ignored for 'train_rest'; it's only used for 'random' or 'test_rest'.
        num_train_per_class=20,   # harmless default, not used here
        num_val=val_ratio,       # float -> ratio
        num_test=num_test,       # float -> ratio
        key="x_future"           # IMPORTANT: our target tensor is snapshot.x_future
    )

    snapshot = splitter(snapshot)

    # -------------------------
    # Return objects (same interface style as your original function)
    # -------------------------
    # Note: all returned graphs keep CURRENT edges (time i). No future edges are used.
    train_data = copy.deepcopy(snapshot)
    val_data = copy.deepcopy(snapshot)
    test_data = copy.deepcopy(snapshot)

    return snapshot, train_data, val_data, test_data


import torch
import numpy as np

def _regression_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict:
    """
    Compute standard regression metrics for node-level forecasting.

    y_true, y_pred: tensors with shape [N] or [N, 1]
    Returns: dict with mse, rmse, mae, r2
    """
    # Flatten to 1D
    y_true = y_true.view(-1).detach().cpu()
    y_pred = y_pred.view(-1).detach().cpu()

    # Guard against empty tensors
    if y_true.numel() == 0:
        return {"mse": float("nan"), "rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}

    diff = y_pred - y_true
    mse = torch.mean(diff ** 2).item()
    rmse = float(np.sqrt(mse))
    mae = torch.mean(torch.abs(diff)).item()

    # R^2 = 1 - SS_res/SS_tot  (undefined if variance is zero)
    y_mean = torch.mean(y_true)
    ss_res = torch.sum((y_true - y_pred) ** 2)
    ss_tot = torch.sum((y_true - y_mean) ** 2)
    if ss_tot.item() == 0.0:
        r2 = float("nan")
    else:
        r2 = (1.0 - (ss_res / ss_tot)).item()

    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


import numpy as np
import torch

def train_live_model_future_node_regression(
    model,
    model_name,
    dataset_str,
    dataset_name,
    target_feat_idx: int = 0,
    device: str = "cpu",
    train_ratio: float = 0.75,
    val_ratio: float = 0.0,
    patience: int = 10,          # used only if val_ratio > 0
    loss_name: str = "mse",      # "mse" or "smoothl1"
):
    """
    Live update training for future node regression with MULTI-EPOCH training per snapshot.

    For each time step i:
      - Input graph: snapshot i (x_i, edge_index_i)
      - Target: snapshot.x_future = snapshots[i+1].x[:, target_feat_idx]
      - Split: node-level masks train/val/test

    Metrics: RMSE/MAE/MSE/R^2 on test nodes per snapshot + averaged over time.
    """

    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)

    optimizer = torch.optim.Adam(model.parameters(), lr=lrs[dataset_str])
    model.reset_parameters()
    model = model.to(device)

    num_epochs = epochs[dataset_str]

    # Choose regression loss
    if loss_name.lower() == "smoothl1":
        loss_fn = torch.nn.SmoothL1Loss()
    elif loss_name.lower() == "mse":
        loss_fn = torch.nn.MSELoss()
    else:
        raise ValueError("loss_name must be 'mse' or 'smoothl1'.")

    eval_singles = []
    rmse_singles = []
    mae_singles = []

    for i in range(len(snapshots) - 1):
        snapshot, train_data, val_data, test_data = build_snapshot_split_future_node_regression(
            snapshots=snapshots,
            dataset=dataset,
            dataset_str=dataset_str,
            i=i,
            target_feat_idx=target_feat_idx,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            keep_target_2d=True,
        )

        snapshot = snapshot.to(device)

        best_state_dict = None
        best_val_rmse = float("inf")
        patience_left = patience

        # -------------------------
        # Train for multiple epochs on this snapshot
        # -------------------------
        for ep in range(num_epochs):
            model.train()
            optimizer.zero_grad()

            # If your model does not use edge_attr, safely pass None
            edge_attr = getattr(snapshot, "edge_attr", None)

            # Forward
            pred = model(snapshot.x, snapshot.edge_index, edge_attr)

            # Train loss on train nodes only
            y_train = snapshot.x_future[snapshot.train_mask]
            pred_train = pred[snapshot.train_mask].view_as(y_train)

            loss = loss_fn(pred_train, y_train)
            loss.backward()
            optimizer.step()

            # -------------------------
            # Optional early stopping on validation RMSE
            # -------------------------
            if val_ratio > 0.0 and snapshot.val_mask is not None and snapshot.val_mask.any():
                model.eval()
                with torch.no_grad():
                    pred_val = model(snapshot.x, snapshot.edge_index, edge_attr)
                    y_val = snapshot.x_future[snapshot.val_mask]
                    pred_val = pred_val[snapshot.val_mask].view_as(y_val)

                    val_metrics = _regression_metrics(y_val, pred_val)
                    val_rmse = val_metrics["rmse"]

                if val_rmse < best_val_rmse:
                    best_val_rmse = val_rmse
                    best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    patience_left = patience
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        break

        # Restore best model for this snapshot (only if we used validation)
        if val_ratio > 0.0 and best_state_dict is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

        # -------------------------
        # Evaluate on test nodes
        # -------------------------
        model.eval()
        with torch.no_grad():
            edge_attr = getattr(snapshot, "edge_attr", None)
            pred = model(snapshot.x, snapshot.edge_index, edge_attr)

            y_test = snapshot.x_future[snapshot.test_mask]
            pred_test = pred[snapshot.test_mask].view_as(y_test)

            metrics = _regression_metrics(y_test, pred_test)
            metrics["snapshot_idx"] = i

        print(f"Snapshot: {i}")
        print(f"\t{model_name} Test RMSE: {metrics['rmse']:.6f}")
        print(f"\t{model_name} Test MAE:  {metrics['mae']:.6f}")
        print(f"\t{model_name} Test R^2:  {metrics['r2']:.6f}")

        rmse_singles.append(metrics["rmse"])
        mae_singles.append(metrics["mae"])
        eval_singles.append(metrics)

    rmse_all = float(np.nanmean(rmse_singles)) if rmse_singles else float("nan")
    mae_all = float(np.nanmean(mae_singles)) if mae_singles else float("nan")

    print(f"{model_name} over time - Avg Test RMSE: {rmse_all:.6f}")
    print(f"{model_name} over time - Avg Test MAE:  {mae_all:.6f}")

    return model, eval_singles


def train_evolvegcn_future_node_regression(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_feat_idx: int = 0,
    device: str = "cpu",
):
    """
    Wrapper to train EvolveGCN on a future node regression benchmark.

    Differences vs. link prediction:
    - No negative sampling (ns) and no new_edges_only filtering (they are edge-task concepts).
    - Uses node regression metrics (RMSE/MAE/MSE/R^2) through train_live_model_future_node_regression().
    - Predicts a single future node feature: snapshots[i+1].x[:, target_feat_idx].
    """

    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_node_regression(
        model=model,
        model_name="evolvegcn",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_feat_idx=target_feat_idx,
        device=device,
    )

def train_gcrngru_future_node_regression(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_feat_idx: int = 0,
    device: str = "cpu",
):
    """
    Wrapper to train GCRNGRU on a future node regression benchmark.
    """

    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_node_regression(
        model=model,
        model_name="gcrngru",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_feat_idx=target_feat_idx,
        device=device,
    )

def train_gnca_future_node_regression(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_feat_idx: int = 0,
    device: str = "cpu",
):
    """
    Wrapper to train GCN/GAT/GIN on a future node regression benchmark.
    """

    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_node_regression(
        model=model,
        model_name="gnca",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_feat_idx=target_feat_idx,
        device=device,
    )

def train_linear_future_node_regression(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_feat_idx: int = 0,
    device: str = "cpu",
):
    """
    Wrapper to train MLP on a future node regression benchmark.
    """

    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_node_regression(
        model=model,
        model_name="linear",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_feat_idx=target_feat_idx,
        device=device,
    )

import torch

def train_roland_future_node_regression(
    model_str,
    dataset_str,
    dataset_name,
    target_feat_idx: int = 0,
    device: str = "cpu",
):
    """
    Train and evaluate ROLAND in the live update setting for FUTURE NODE REGRESSION.

    - One-step-ahead: use snapshot i to predict a single node feature at snapshot i+1.
    - Target is stored in snapshot.x_future (NOT snapshot.y).
    - Uses only current edges (snapshot.edge_index at time i).
    - Metrics: RMSE / MAE / MSE / R^2 (regression).
    """

    roland = load_model_node(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)

    roland = roland.to(device)
    rolopt = torch.optim.Adam(params=roland.parameters(), lr=lrs[dataset_str])
    roland.reset_parameters()

    eval_singles = []
    rmse_test_singles = []
    mae_test_singles = []

    num_snap = len(snapshots)

    # ROLAND-specific state (kept as in your original code)
    num_nodes = snapshots[0].num_nodes
    hidden_dim = dataset_dim[dataset_str]["hidden_dim"]

    last_embeddings = [
        torch.zeros((num_nodes, hidden_dim)),
        torch.zeros((num_nodes, hidden_dim)),
    ]

    # One-step-ahead => last snapshot has no i+1 target
    for i in range(num_snap - 1):

        # Build snapshot + node split; stores target in snapshot.x_future
        snapshot, train_data, val_data, test_data = build_snapshot_split_future_node_regression(
            snapshots=snapshots,
            dataset=dataset,
            dataset_str=dataset_str,
            i=i,
            target_feat_idx=target_feat_idx,  # default 0 is correct for single feature
            train_ratio=0.75,
            val_ratio=0.0,
            keep_target_2d=True,
        )

        # TRAIN AND TEST THE MODEL FOR THE CURRENT SNAPSHOT
        # NOTE: roland_train_single_snapshot must be adapted for regression:
        #       it should train with MSE (or SmoothL1) on train_mask using snapshot.x_future,
        #       and return predictions (or at least eval metrics) on test_mask.
        roland, rolopt, eval_test, last_embeddings = roland_train_single_snapshot_regression(
            roland,
            snapshot,
            dataset_str,
            train_data,
            val_data,
            test_data,
            i,
            last_embeddings,
            rolopt,
            device,
        )

        # Expect eval_test to contain regression metrics
        rmse = eval_test["rmse"]
        mae = eval_test["mae"]
        r2 = eval_test.get("r2", float("nan"))

        print(f"Snapshot: {i}")
        print(f"\tROLAND Test RMSE: {rmse:.6f}")
        print(f"\tROLAND Test MAE:  {mae:.6f}")
        print(f"\tROLAND Test R^2:  {r2:.6f}")

        rmse_test_singles.append(rmse)
        mae_test_singles.append(mae)
        eval_singles.append(eval_test)

    rmse_all = float(np.nanmean(rmse_test_singles)) if len(rmse_test_singles) else float("nan")
    mae_all = float(np.nanmean(mae_test_singles)) if len(mae_test_singles) else float("nan")

    print(f"ROLAND over time - Avg Test RMSE: {rmse_all:.6f}")
    print(f"ROLAND over time - Avg Test MAE:  {mae_all:.6f}")

    return roland, eval_singles

def roland_train_single_snapshot_regression(
    model,
    data,
    dataset_str,
    train_data,
    val_data,
    test_data,
    isnap,
    last_embeddings,
    optimizer,
    device="cpu",
    verbose=False,
    patience: int = 10,
):
    """
    Train ROLAND on one snapshot for FUTURE NODE REGRESSION.

    - Target is data.x_future (do NOT overwrite data.y).
    - Uses node masks: train_mask / val_mask / test_mask.
    - Early stopping: validation RMSE (lower is better).
    """

    model = model.to(device)
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)
    data = data.to(device)

    # Ensure embeddings are on device (note: .to(device) is not in-place on plain tensors)
    last_embeddings = [emb.to(device) for emb in last_embeddings]

    if not hasattr(train_data, "x_future"):
        raise AttributeError("train_data.x_future not found. You must store the regression target in x_future.")

    num_epochs = epochs[dataset_str]

    # Loss for regression (MSE). You can switch to SmoothL1Loss() if you prefer robustness.
    loss_fn = torch.nn.MSELoss()

    best_val_rmse = float("inf")
    best_epoch = -1
    best_model = model
    best_current_embeddings = None
    patience_left = patience

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()

        # Forward pass without link-prediction inputs.
        pred, current_embeddings, state_id = model(
            train_data.x,
            train_data.edge_index,
            isnap=isnap,
            previous_embeddings=last_embeddings,
            edge_attr=getattr(train_data, "edge_attr", None),
        )

        # Train loss on train nodes only
        train_mask = train_data.train_mask
        y_true = train_data.x_future[train_mask]
        y_pred = pred[train_mask].view_as(y_true)

        loss = loss_fn(y_pred, y_true)
        loss.backward()
        optimizer.step()

        if hasattr(model, "update_memory"):
            try:
                # A safe minimal choice: update with observed edges only (no labels).
                # If your update_memory signature is different, this will throw and we skip.
                model.update_memory(train_data.train_mask.nonzero(as_tuple=False).view(-1), None, state_id)
            except TypeError:
                # Fallback: do nothing
                pass

        # -------------------------
        # Validation (early stopping)
        # -------------------------
        if val_data is not None and hasattr(val_data, "val_mask") and val_data.val_mask is not None and val_data.val_mask.any():
            eval_val = roland_test_live_regression(
                model=model,
                train_data=train_data,
                eval_data=val_data,
                full_data=data,
                isnap=isnap,
                last_embeddings=last_embeddings,
                device=device,
            )
            val_rmse = eval_val["rmse"]
        else:
            # If you don't use validation, you can early-stop on training loss instead.
            val_rmse = float(loss.detach().cpu().item())

        improved = val_rmse < best_val_rmse

        if improved:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_model = model
            best_current_embeddings = current_embeddings
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

        if verbose:
            print(
                f"Epoch {epoch:03d} | Train MSE: {loss.item():.6f} | "
                f"Val RMSE: {val_rmse:.6f} | Best Val RMSE: {best_val_rmse:.6f}"
            )

    # -------------------------
    # Final test evaluation
    # -------------------------

    eval_test = roland_test_live_regression(
        model=best_model,
        train_data=train_data,
        eval_data=test_data,
        full_data=data,
        isnap=isnap,
        last_embeddings=last_embeddings,
        device=device,
    )

    if verbose:
        print(f"Best Epoch: {best_epoch} | Best Val RMSE: {best_val_rmse:.6f}")

    return best_model, optimizer, eval_test, best_current_embeddings

@torch.no_grad()
def roland_test_live_regression(
    model,
    train_data,
    eval_data,
    full_data,
    isnap,
    last_embeddings,
    device="cpu",
):
    """
    Evaluate node regression on eval_data using eval_data.<mask> and eval_data.x_future.

    We run the model on the full current snapshot graph structure (same as training).
    """
    model.eval()

    # Move to device (defensive)
    train_data = train_data.to(device)
    eval_data = eval_data.to(device)
    full_data = full_data.to(device)

    # Forward pass:
    # IMPORTANT: no link prediction arguments are passed.
    pred, current_embeddings, state_id = model(
        train_data.x,
        train_data.edge_index,
        isnap=isnap,
        previous_embeddings=last_embeddings,
        edge_attr=getattr(train_data, "edge_attr", None),
    )

    # Pick the right mask based on which split object we are evaluating
    if hasattr(eval_data, "test_mask") and eval_data.test_mask is not None and eval_data.test_mask.any():
        mask = eval_data.test_mask
    elif hasattr(eval_data, "val_mask") and eval_data.val_mask is not None and eval_data.val_mask.any():
        mask = eval_data.val_mask
    else:
        mask = eval_data.train_mask

    if not hasattr(eval_data, "x_future"):
        raise AttributeError("eval_data.x_future not found. Build targets as data.x_future for regression.")

    y_true = eval_data.x_future[mask]
    y_pred = pred[mask].view_as(y_true)

    metrics = _regression_metrics(y_true, y_pred)

    # You may want to return embeddings/state too if useful
    metrics["state_id"] = state_id
    return metrics

import numpy as np
import torch

def train_tgnn_mem_future_node_regression(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_feat_idx: int = 0,     # default 0 because you have only one feature
    device: str = "cpu",
):
    """
    Train and evaluate TGNN-mem in the live update setting for FUTURE NODE REGRESSION.
    """

    roland = load_model_node(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)

    roland = roland.to(device)

    eval_singles = []
    rmse_test_singles = []
    mae_test_singles = []

    rolopt = torch.optim.Adam(params=roland.parameters(), lr=lrs[dataset_str])
    roland.reset_parameters()

    num_snap = len(snapshots)

    num_nodes = snapshots[0].num_nodes
    hidden_dim = dataset_dim[dataset_str]["hidden_dim"]

    last_embeddings = [
        torch.zeros((num_nodes, hidden_dim)),
        torch.zeros((num_nodes, hidden_dim)),
    ]

    # One-step-ahead regression => last snapshot has no i+1 target
    for i in range(num_snap - 1):

        # Build the node regression snapshot split (stores target in .x_future)
        snapshot, train_data, val_data, test_data = build_snapshot_split_future_node_regression(
            snapshots=snapshots,
            dataset=dataset,
            dataset_str=dataset_str,
            i=i,
            target_feat_idx=target_feat_idx,
            train_ratio=0.75,
            val_ratio=0.0,      # set > 0 if you want validation + early stopping
            keep_target_2d=True,
        )

        # Train and evaluate on the current snapshot (REGRESSION)
        roland, rolopt, eval_test, last_embeddings = roland_train_single_snapshot_regression(
            model=roland,
            data=snapshot,
            dataset_str=dataset_str,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            isnap=i,
            last_embeddings=last_embeddings,
            optimizer=rolopt,
            device=device,
            verbose=False,
        )

        # Save and display evaluation (regression metrics)
        rmse = eval_test["rmse"]
        mae = eval_test["mae"]
        r2 = eval_test.get("r2", float("nan"))

        print(f"Snapshot: {i}")
        print(f"\TGNN-mem Test RMSE: {rmse:.6f}")
        print(f"\TGNN-mem Test MAE:  {mae:.6f}")
        print(f"\TGNN-mem Test R^2:  {r2:.6f}")

        rmse_test_singles.append(rmse)
        mae_test_singles.append(mae)
        eval_singles.append(eval_test)

    # Average over time
    rmse_all = float(np.nanmean(rmse_test_singles)) if rmse_test_singles else float("nan")
    mae_all = float(np.nanmean(mae_test_singles)) if mae_test_singles else float("nan")

    print(f"TGNN-mem over time - Avg Test RMSE: {rmse_all:.6f}")
    print(f"TGNN-mem over time - Avg Test MAE:  {mae_all:.6f}")

    return roland, eval_singles

def train_dygformer_future_node_regression(
    model_str: str,
    dataset_str: str,
    dataset_name: str,
    target_feat_idx: int = 0,
    device: str = "cpu",
):
    """
    Wrapper to train NodeDygformer on a future node regression benchmark.

    Uses the shared live node-regression loop because NodeDygformer follows
    the standard node-regression forward API:

        model(x, edge_index, edge_attr)

    It predicts snapshots[i+1].x[:, target_feat_idx] from snapshot i.
    """

    model = load_model_node(model_str, dataset_str)

    return train_live_model_future_node_regression(
        model=model,
        model_name="dygformer",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        target_feat_idx=target_feat_idx,
        device=device,
    )

# test_node_streaming.py
import copy
import numpy as np
import torch

def roland_test_streaming_node(model, dataset, dataset_str, device='cpu'):
    """
    Streaming setting for next future gene expression.
    """
    model.eval()
    model.to(device)

    _, val_data, test_data = train_val_test_split(dataset, dataset_str)


    emb = None
    for i in range(len(val_data)):
        snap = copy.deepcopy(val_data[i])
        if not hasattr(snap, 'x') or snap.x is None:
            snap.x = torch.ones(snap.num_nodes, 1)
        snap.to(device)

        try:
            h, emb, _ = model(snap.x, snap.edge_index, snap.edge_attr, isnap=i)
        except TypeError:
            try:
                h, emb, _ = model(snap.x, snap.edge_index, snap.edge_attr, previous_embeddings=None, isnap=i)
            except TypeError:
                h, emb, _ = model(snap.x, snap.edge_index, snap.edge_attr, isnap=i)

    mae_list = []

    for i in range(len(test_data) - 1):
        # Build snapshot + node split; stores target in snapshot.x_future
        cur_snap, _, _, _ = build_snapshot_split_future_node_regression(
            snapshots=test_data,
            dataset=dataset,
            dataset_str=dataset_str,
            i=i,
            target_feat_idx=0,  # default 0 is correct for single feature
            train_ratio=0.75,
            val_ratio=0.0,
            keep_target_2d=True,
        )

        if not hasattr(cur_snap, 'x') or cur_snap.x is None:
            cur_snap.x = torch.ones(cur_snap.num_nodes, 1)

        target_tensor = cur_snap.x_future

        cur_snap.to(device)
        target_tensor = target_tensor.to(device)

        try:
            h, emb, _ = model(cur_snap.x, cur_snap.edge_index, cur_snap.edge_attr, previous_embeddings=emb, isnap=i)
        except TypeError:
            try:
                h, emb, _ = model(cur_snap.x, cur_snap.edge_index, cur_snap.edge_attr, previous_embeddings=emb, isnap=i)
            except TypeError:
                h, emb, _ = model(cur_snap.x, cur_snap.edge_index, cur_snap.edge_attr, isnap=i)

        pred = h.cpu().detach().numpy()
        targ = target_tensor.cpu().detach().numpy()

        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)
        if targ.ndim == 1:
            targ = targ.reshape(-1, 1)

        if pred.shape[0] != targ.shape[0]:
            min_n = min(pred.shape[0], targ.shape[0])
            print(f'Warning: pred nodes ({pred.shape[0]}) != target nodes ({targ.shape[0]}). Truncating to {min_n}.')
            pred = pred[:min_n]
            targ = targ[:min_n]

        if pred.shape[1] != targ.shape[1]:
            if targ.shape[1] == 1:
                pred = pred[:, :1]
            elif pred.shape[1] == 1:
                pred = np.repeat(pred, targ.shape[1], axis=1)
            else:
                min_f = min(pred.shape[1], targ.shape[1])
                pred = pred[:, :min_f]
                targ = targ[:, :min_f]

        # MAE
        mae = float(np.mean(np.abs(pred - targ)))

        print(f'test snap {i} MAE: {mae:.6f}')
        mae_list.append(mae)

    if len(mae_list) > 0:
        avg_mae = sum(mae_list) / len(mae_list)
        print(f'Average MAE over test: {avg_mae:.6f}')
    else:
        print('No test snapshots evaluated (no valid future targets found).')

    return mae_list

def roland_inference(model, dataset, dataset_str, device='cpu'):
    """
    Streaming inference on TRAIN snapshots only.

    No training is performed here.
    The model is evaluated in pure inference mode using the train split
    returned by train_val_test_split.

    Computes MAE exactly like roland_test_streaming_node, but on train_data.
    """

    import copy
    import torch
    import numpy as np

    model.eval()
    model.to(device)

    train_data, _, _ = train_val_test_split(dataset, dataset_str)

    emb = None
    mae_list = []

    #
    # Warm-up streaming over train snapshots
    # to build temporal embeddings progressively
    #
    for i in range(len(train_data) - 1):

        cur_snap, _, _, _ = build_snapshot_split_future_node_regression(
            snapshots=train_data,
            dataset=dataset,
            dataset_str=dataset_str,
            i=i,
            target_feat_idx=0,
            train_ratio=0.75,
            val_ratio=0.0,
            keep_target_2d=True,
        )

        if not hasattr(cur_snap, 'x') or cur_snap.x is None:
            cur_snap.x = torch.ones(cur_snap.num_nodes, 1)

        target_tensor = cur_snap.x_future

        cur_snap.to(device)
        target_tensor = target_tensor.to(device)

        with torch.no_grad():
            try:
                h, emb, _ = model(
                    cur_snap.x,
                    cur_snap.edge_index,
                    cur_snap.edge_attr,
                    previous_embeddings=emb,
                    isnap=i
                )
            except TypeError:
                try:
                    h, emb, _ = model(
                        cur_snap.x,
                        cur_snap.edge_index,
                        cur_snap.edge_attr,
                        isnap=i
                    )
                except TypeError:
                    h, emb, _ = model(
                        cur_snap.x,
                        cur_snap.edge_index,
                        cur_snap.edge_attr
                    )

        pred = h.cpu().detach().numpy()
        targ = target_tensor.cpu().detach().numpy()

        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)

        if targ.ndim == 1:
            targ = targ.reshape(-1, 1)

        #
        # Align node dimensions
        #
        if pred.shape[0] != targ.shape[0]:
            min_n = min(pred.shape[0], targ.shape[0])

            print(
                f'Warning: pred nodes ({pred.shape[0]}) '
                f'!= target nodes ({targ.shape[0]}). '
                f'Truncating to {min_n}.'
            )

            pred = pred[:min_n]
            targ = targ[:min_n]

        #
        # Align feature dimensions
        #
        if pred.shape[1] != targ.shape[1]:

            if targ.shape[1] == 1:
                pred = pred[:, :1]

            elif pred.shape[1] == 1:
                pred = np.repeat(pred, targ.shape[1], axis=1)

            else:
                min_f = min(pred.shape[1], targ.shape[1])
                pred = pred[:, :min_f]
                targ = targ[:, :min_f]

        mae = float(np.mean(np.abs(pred - targ)))

        print(f'train snap {i} MAE: {mae:.6f}')

        mae_list.append(mae)

    if len(mae_list) > 0:
        avg_mae = sum(mae_list) / len(mae_list)
        print(f'Average MAE over train inference: {avg_mae:.6f}')
    else:
        print('No train snapshots evaluated.')

    return mae_list

def test_expressioncopy(
    dataset_str,
    dataset_name,
    target_feat_idx: int = 0,
    device: str = "cpu",
):
    """
    ExpressionCopy baseline for future gene expression forecasting.

    Behavior:
    - For the first 12 snapshots:
      predict the average of all past expressions for each node.
      For snapshot 0, fallback to current expression.
    - For snapshots >= 12:
      copy the expression from the corresponding snapshot in the previous cycle:
      snapshot 12 copies snapshot 0,
      snapshot 13 copies snapshot 1,
      ...
      snapshot 22 copies snapshot 10.

    Task:
    - Input at time i, target is expression at time i+1.
    - Reports RMSE / MAE / MSE / R^2.
    """

    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)

    eval_singles = []
    rmse_singles = []
    mae_singles = []

    expression_memory = []

    num_snap = len(snapshots)

    for i in range(num_snap - 1):
        print(f"Snapshot: {i}")

        cur_snap = copy.deepcopy(snapshots[i])
        future_snap = copy.deepcopy(snapshots[i + 1])

        if cur_snap.x is None:
            raise ValueError("cur_snap.x is None: cannot copy expression.")

        if future_snap.x is None:
            raise ValueError("future_snap.x is None: cannot build future target.")

        if cur_snap.num_nodes != future_snap.num_nodes:
            raise ValueError(
                f"num_nodes mismatch at snapshot {i}: "
                f"{cur_snap.num_nodes} vs {future_snap.num_nodes}"
            )

        cur_expr = cur_snap.x[:, target_feat_idx].view(-1, 1).detach().cpu()
        y_true = future_snap.x[:, target_feat_idx].view(-1, 1).detach().cpu()

        if i < 12:
            if len(expression_memory) == 0:
                y_pred = cur_expr
            else:
                y_pred = torch.stack(expression_memory, dim=0).mean(dim=0)
        else:
            copied_snapshot_idx = i - 12
            y_pred = expression_memory[copied_snapshot_idx]

        metrics = _regression_metrics(y_true, y_pred)
        metrics["snapshot_idx"] = i

        print(f"\tExpressionCopy Test RMSE: {metrics['rmse']:.6f}")
        print(f"\tExpressionCopy Test MAE:  {metrics['mae']:.6f}")
        print(f"\tExpressionCopy Test R^2:  {metrics['r2']:.6f}")

        rmse_singles.append(metrics["rmse"])
        mae_singles.append(metrics["mae"])
        eval_singles.append(metrics)

        expression_memory.append(cur_expr)

    rmse_all = float(np.nanmean(rmse_singles)) if rmse_singles else float("nan")
    mae_all = float(np.nanmean(mae_singles)) if mae_singles else float("nan")

    print(f"ExpressionCopy over time - Avg Test RMSE: {rmse_all:.6f}")
    print(f"ExpressionCopy over time - Avg Test MAE:  {mae_all:.6f}")

    return eval_singles