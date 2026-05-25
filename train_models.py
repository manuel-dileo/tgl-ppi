from torch_geometric.utils import negative_sampling
from torch_geometric.transforms import RandomLinkSplit, RandomNodeSplit
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, precision_score, recall_score
import torch_geometric

from dataset import load_dataset
from models import load_model, dataset_dim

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
        'test_split': 23+2
    },
    'grn':{
        'train_split': 35,
        'val_split': 35+5,
        'test_split': 35+5+10
    },
    'grn-pancreas':{
        'train_split': 10,
        'val_split': 10+1,
        'test_split': 10+1+3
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

def active_negative_sampling(edge_index, num_neg_samples, undirected=True):
    """
    Sample negative edges among active nodes only (original node IDs).
    """
    device = edge_index.device

    # nodi attivi
    active_nodes = torch.unique(edge_index).tolist()

    # edge positivi (per controllo appartenenza)
    pos_edges = set(map(tuple, edge_index.t().tolist()))
    if undirected:
        pos_edges |= set((v, u) for (u, v) in pos_edges)

    neg_edges = set()

    while len(neg_edges) < num_neg_samples:
        u, v = random.sample(active_nodes, 2)
        if (u, v) not in pos_edges:
            neg_edges.add((u, v))

    neg_edge_index = torch.tensor(list(neg_edges), dtype=torch.long, device=device).t()
    return neg_edge_index

def build_snapshot_split(
    snapshots,
    dataset,
    dataset_str,
    i,
    ns,
    historical_edges_set,
    new_edges_only=False
):
    snapshot = copy.deepcopy(snapshots[i])

    if snapshot.x is None:
        snapshot.x = torch.ones(snapshot.num_nodes, 1)

    # Train/Val split
    transform = RandomLinkSplit(num_val=0.0, num_test=0.25)
    train_data, _, val_data = transform(snapshot)

    # Test snapshot
    if i != (len(snapshots) - 1):
        test_data = copy.deepcopy(snapshots[i + 1])
    else:
        test_data = dataset[
            dataset_split_point[dataset_str]['train_split']
        ]

    # -------------------------
    # NEW EDGES FILTERING
    # -------------------------
    if new_edges_only:
        current_edges = set(map(tuple, test_data.edge_index.t().tolist()))
        new_edges = current_edges - historical_edges_set

        if len(new_edges) == 0:
            # No new edges → return empty test set
            test_data.edge_index = torch.empty((2, 0), dtype=torch.long)
            num_pos_edge = 0
        else:
            new_edge_tensor = torch.tensor(
                list(new_edges),
                dtype=torch.long
            ).t()

            test_data.edge_index = new_edge_tensor
            num_pos_edge = new_edge_tensor.size(1)
    else:
        num_pos_edge = test_data.edge_index.size(1)

    # -------------------------
    # Negative sampling
    # -------------------------
    if num_pos_edge > 0:

        if ns == 'random':
            future_neg_edge_index = negative_sampling(
                edge_index=test_data.edge_index,
                num_nodes=test_data.num_nodes,
                num_neg_samples=num_pos_edge
            )

        elif ns == 'historical':
            current_edges = set(map(tuple, test_data.edge_index.t().tolist()))
            historical_neg = [
                e for e in historical_edges_set if e not in current_edges
            ]

            if len(historical_neg) > num_pos_edge:
                historical_neg = random.sample(historical_neg, num_pos_edge)

            if len(historical_neg) == 0:
                future_neg_edge_index = negative_sampling(
                    edge_index=test_data.edge_index,
                    num_nodes=test_data.num_nodes,
                    num_neg_samples=num_pos_edge
                )
            else:
                future_neg_edge_index = torch.tensor(
                    historical_neg,
                    dtype=torch.long
                ).t()

        elif ns == 'active':
            future_neg_edge_index = active_negative_sampling(
                edge_index=test_data.edge_index,
                num_neg_samples=num_pos_edge
            )

        else:
            raise ValueError(f"Unknown negative sampling strategy: {ns}")

        test_data.edge_label = torch.cat([
            torch.ones(num_pos_edge),
            torch.zeros(future_neg_edge_index.size(1))
        ])

        test_data.edge_label_index = torch.cat(
            [test_data.edge_index, future_neg_edge_index],
            dim=-1
        )

    else:
        test_data.edge_label = torch.empty(0)
        test_data.edge_label_index = torch.empty((2, 0), dtype=torch.long)

    return snapshot, train_data, val_data, test_data


def train_live_model(
    model,
    model_name,
    dataset_str,
    dataset_name,
    ns='random',
    new_edges_only=False,
    device='cpu'
):
    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)

    optimizer = torch.optim.Adam(
        params=model.parameters(),
        lr=lrs[dataset_str]
    )

    model.reset_parameters()

    eval_singles = []
    avgpr_singles = []
    historical_edges_set = set()

    for i in range(len(snapshots)):

        snapshot, train_data, val_data, test_data = build_snapshot_split(
            snapshots,
            dataset,
            dataset_str,
            i,
            ns,
            historical_edges_set,
            new_edges_only = new_edges_only
        )

        snapshot_edges = set(map(tuple, snapshot.edge_index.t().tolist()))
        historical_edges_set |= snapshot_edges

        model, eval_test, optimizer = ev_train_single_snapshot(
            model,
            snapshot,
            dataset_str,
            train_data,
            val_data,
            test_data,
            optimizer,
            device=device
        )

        avgpr = eval_test['auprc']
        print(f"Snapshot: {i}")
        print(f"\t{model_name} AUPRC Test: {avgpr}")

        avgpr_singles.append(avgpr)
        eval_singles.append(eval_test)

    avgpr_all = sum(avgpr_singles) / len(avgpr_singles)
    print(f"{model_name} AUPRC over time (training): Test: {avgpr_all}")

    return model, eval_singles



def train_evolvegcn(model_str, dataset_str, dataset_name, ns='random', new_edges_only=False, device='cpu'):
    model = load_model(model_str, dataset_str)

    return train_live_model(
        model,
        model_name="EvolveGCN",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only = new_edges_only,
        device=device
    )

def train_gnca(model_str, dataset_str, dataset_name, ns='random', new_edges_only=False, device='cpu'):
    model = load_model(model_str, dataset_str)

    return train_live_model(
        model,
        model_name="GNCA",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only = new_edges_only,
        device=device
    )


def train_gcrngru(model_str, dataset_str, dataset_name, ns='random', new_edges_only=False, device='cpu'):
    model = load_model(model_str, dataset_str)

    return train_live_model(
        model,
        model_name="GCRN-GRU",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only = new_edges_only,
        device=device
    )

def train_roland(model_str, dataset_str, dataset_name, ns='random', new_edges_only=False, device='cpu'):
    """
        Train and evaluate ROLAND in the live update setting
    """

    roland = load_model(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)

    eval_singles = []
    avgpr_test_singles = []

    rolopt = torch.optim.Adam(params=roland.parameters(), lr=lrs[dataset_str])
    roland.reset_parameters()

    num_snap = len(snapshots)
    input_channels = dataset_dim[dataset_str]['input_dim']
    num_nodes = snapshots[0].num_nodes
    hidden_dim = dataset_dim[dataset_str]['hidden_dim']

    last_embeddings = [
        torch.Tensor([[0 for _ in range(hidden_dim)] for _ in range(num_nodes)]),
        torch.Tensor([[0 for _ in range(hidden_dim)] for _ in range(num_nodes)])
    ]

    historical_edges_set = set()

    for i in range(num_snap):

        # ✅ Use shared snapshot builder
        snapshot, train_data, val_data, test_data = build_snapshot_split(
            snapshots,
            dataset,
            dataset_str,
            i,
            ns,
            historical_edges_set,
            new_edges_only = new_edges_only
        )

        snapshot_edges = set(map(tuple, snapshot.edge_index.t().tolist()))
        historical_edges_set |= snapshot_edges

        # TRAIN AND TEST THE MODEL FOR THE CURRENT SNAP
        roland, rolopt, eval_test, last_embeddings = \
            roland_train_single_snapshot(
                roland,
                snapshot,
                dataset_str,
                train_data,
                val_data,
                test_data,
                i,
                last_embeddings,
                rolopt,
                device
            )

        # SAVE AND DISPLAY EVALUATION
        avgpr_test = eval_test['auprc']
        print(f'Snapshot: {i}\n\t{model_str} AVGPR Test: {avgpr_test}')

        avgpr_test_singles.append(avgpr_test)
        eval_singles.append(eval_test)

    avgpr_test_all = sum(avgpr_test_singles) / len(avgpr_test_singles)

    print(f'{model_str} AVGPR over time Test: {avgpr_test_all}')

    return roland, eval_singles


def train_roland_mem(model_str, dataset_str, dataset_name, ns='random', new_edges_only=False, device='cpu'):
    """
        Train and evaluate ROLAND mem in the live update setting
    """

    roland = load_model(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)

    eval_singles = []
    avgpr_test_singles = []

    rolopt = torch.optim.Adam(params=roland.parameters(), lr=lrs[dataset_str])
    roland.reset_parameters()

    num_snap = len(snapshots)
    input_channels = dataset_dim[dataset_str]['input_dim']
    num_nodes = snapshots[0].num_nodes
    hidden_dim = dataset_dim[dataset_str]['hidden_dim']

    last_embeddings = [
        torch.Tensor([[0 for _ in range(hidden_dim)] for _ in range(num_nodes)]),
        torch.Tensor([[0 for _ in range(hidden_dim)] for _ in range(num_nodes)])
    ]

    historical_edges_set = set()

    for i in range(num_snap):

        # ✅ Use shared snapshot builder
        snapshot, train_data, val_data, test_data = build_snapshot_split(
            snapshots,
            dataset,
            dataset_str,
            i,
            ns,
            historical_edges_set,
            new_edges_only = new_edges_only
        )

        snapshot_edges = set(map(tuple, snapshot.edge_index.t().tolist()))
        historical_edges_set |= snapshot_edges

        # TRAIN AND TEST THE MODEL FOR THE CURRENT SNAP
        roland, rolopt, eval_test, last_embeddings = \
            roland_train_single_snapshot(
                roland,
                snapshot,
                dataset_str,
                train_data,
                val_data,
                test_data,
                i,
                last_embeddings,
                rolopt,
                device
            )

        # SAVE AND DISPLAY EVALUATION
        avgpr_test = eval_test['auprc']
        print(f'Snapshot: {i}\n\t{model_str} AVGPR Test: {avgpr_test}')

        avgpr_test_singles.append(avgpr_test)
        eval_singles.append(eval_test)

    avgpr_test_all = sum(avgpr_test_singles) / len(avgpr_test_singles)

    print(f'{model_str} AVGPR over time Test: {avgpr_test_all}')

    return roland, eval_singles

epochs = {
    'bitcoinotc': 500,
    'reddit-title': 500,
    'email-eu': 1000,
    'ppi': 1000,
    'montevideobus': 1000,
    'grn': 100
}

def ev_train_single_snapshot(model, data, dataset_str, train_data, val_data, test_data,\
                          optimizer, device='cpu', verbose=False):
    
    avgpr_val_max = 0
    best_model = model
    train_data = train_data.to(device)
    best_epoch = -1
    
    tol = 5e-2

    num_epochs = epochs[dataset_str]

    model.to(device)
    train_data.to(device)
    
    for epoch in range(num_epochs):
        model.train()
        ## Note
        ## 1. Zero grad the optimizer
        ## 2. Compute loss and backpropagate
        ## 3. Update the model parameters
        optimizer.zero_grad()
            
        pred = model(train_data.x, train_data.edge_index, train_data.edge_label_index, train_data.edge_attr)
        
        loss = model.loss(pred, train_data.edge_label.type_as(pred)) #loss to fine tune on current snapshot
        #print(f'Loss: {loss}')
        loss.backward(retain_graph=True)  # Derive gradients.
        optimizer.step()  # Update parameters based on gradients.

        ##########################################

        eval_val = ev_test_live(model, train_data, val_data, data, device)
        avgpr_score_val = eval_val['auprc']
        
        if avgpr_val_max-tol <= avgpr_score_val:
            avgpr_val_max = avgpr_score_val
            best_epoch = epoch
            best_model = model
        else:
            break

    eval_test = ev_test_live(model, train_data, test_data, data, device)
            
    if verbose:
        print(f'Best Epoch: {best_epoch}')
    #print(f'Best Epoch: {best_epoch}')
    
    return best_model, eval_test, optimizer

def roland_train_single_snapshot(model, data, dataset_str, train_data, val_data, test_data, isnap,\
                          last_embeddings, optimizer, device='cpu', verbose=False):
    
    avgpr_val_max = 0
    best_model = model
    train_data = train_data.to(device)
    best_epoch = -1
    
    tol = 5e-2

    num_epochs = epochs[dataset_str]

    model.to(device)
    train_data.to(device)
    for tnsr in last_embeddings:
        tnsr.to(device)
    
    for epoch in range(num_epochs):
        model.train()
        ## Note
        ## 1. Zero grad the optimizer
        ## 2. Compute loss and backpropagate
        ## 3. Update the model parameters
        optimizer.zero_grad()

        pred,\
        current_embeddings, state_id =\
            model(train_data.x, train_data.edge_index, link_label= train_data.edge_label, edge_label_index = train_data.edge_label_index,\
                  isnap=isnap, previous_embeddings = last_embeddings, edge_attr=train_data.edge_attr)
        
        loss = model.loss(pred, train_data.edge_label.type_as(pred)) #loss to fine tune on current snapshot
        #print(f'Loss: {loss}')

        loss.backward(retain_graph=True)  # Derive gradients.
        optimizer.step()  # Update parameters based on gradients.

        model.update_memory(train_data.edge_label_index, train_data.edge_label, state_id)

        ##########################################

        log = 'Epoch: {:03d}\n AVGPR Train: {:.4f}, Val: {:.4f}, Test: {:.4f}\n MRR Train: {:.4f}, Val: {:.4f}, Test: {:.4f}\n F1-Score Train: {:.4f}, Val: {:.4f}, Test: {:.4f}\n Loss: {}'
        
        eval_val  = roland_test_live(model, train_data, val_data, data, isnap, device)
        avgpr_score_val = eval_val['auprc']
        
        if avgpr_val_max-tol <= avgpr_score_val:
            avgpr_val_max = avgpr_score_val
            best_epoch = epoch
            best_current_embeddings = current_embeddings
            best_model = model
        else:
            break  

    #avgpr_score_train = roland_test(model, train_data, data, isnap, device)
    eval_test = roland_test_live(model, train_data, test_data, data, isnap, device)
            
    if verbose:
        print(f'Best Epoch: {best_epoch}')
    #print(f'Best Epoch: {best_epoch}')
    
    return best_model, optimizer, eval_test, best_current_embeddings

def ev_test_live(model, previous_snap, test_data, data, device='cpu'): 
    model.eval()
    test_data = test_data.to(device)
    previous_snap = previous_snap.to(device)
    h = model(previous_snap.x, previous_snap.edge_index, test_data.edge_label_index, previous_snap.edge_attr)
    pred_cont = torch.sigmoid(h).cpu().detach().numpy()
    label = test_data.edge_label.cpu().detach().numpy()
    avgpr_score = average_precision_score(label, pred_cont)
    auc_score = roc_auc_score(label, pred_cont)
    #precision = precision_score(label, pred_cont)
    #recall = recall_score(label, pred_cont)

    return {'auprc': avgpr_score, 'auc': auc_score}

def roland_test_live(model, previous_snap, test_data, data, isnap, device='cpu'):
    model.eval()
    test_data = test_data.to(device)
    h, *_ = model(previous_snap.x, previous_snap.edge_index, edge_label_index = test_data.edge_label_index, isnap=isnap, edge_attr = previous_snap.edge_attr, training=False)
    pred_cont_link = torch.sigmoid(h).cpu().detach().numpy()
    label_link = test_data.edge_label.cpu().detach().numpy()
    avgpr_score_link = average_precision_score(label_link, pred_cont_link)
    auc_score = roc_auc_score(label_link, pred_cont_link)
    #precision = precision_score(label_link, pred_cont_link)
    #recall = recall_score(label_link, pred_cont_link)

    return {'auprc': avgpr_score_link, 'auc': auc_score}

def roland_nodeclf_test_live(model, train_data, isnap, device='cpu'):
    model.eval()
    h, _ = model(train_data.x, train_data.edge_index, isnap=isnap)
    pred = h[train_data.test_mask].argmax(dim=1).cpu().detach().numpy()
    test_labels = train_data.y[train_data.test_mask].cpu().detach().numpy()
    f1_score_clf = f1_score(test_labels, pred, average='micro')
    return f1_score_clf

def ev_test_streaming(model, dataset, dataset_str, device='cpu'):
    model.eval()
    model.to(device)
    _, val_data, test_data = train_val_test_split(dataset, dataset_str)
    for i in range(len(val_data)):
        snap = copy.deepcopy(val_data[i])
        if snap.x is None:
            snap.x = torch.ones(snap.num_nodes,1)
        snap.edge_label_index = torch.tensor([[0],[0]]).int()
        snap.to(device)
        h = model(snap.x, snap.edge_index, snap.edge_label_index)

    avgpr_test = []
    for i in range(len(test_data)):
        test_snap = copy.deepcopy(test_data[i])
        if test_snap.x is None:
            test_snap.x = torch.ones(test_snap.num_nodes, 1)
        future_neg_edge_index = negative_sampling(
            edge_index=test_snap.edge_index, #positive edges
            num_nodes=test_snap.num_nodes, # number of nodes
            num_neg_samples=test_snap.edge_index.size(1)) # number of neg_sample equal to number of pos_edges
        #edge index ok, edge_label concat, edge_label_index concat
        num_pos_edge = test_snap.edge_index.size(1)
        test_snap.edge_label = torch.Tensor(np.array([1 for i in range(num_pos_edge)] + [0 for i in range(len(future_neg_edge_index[0]))]))
        test_snap.edge_label_index = torch.cat([test_snap.edge_index, future_neg_edge_index], dim=-1)
        test_snap.to(device)
        h = model(snap.x, snap.edge_index, test_snap.edge_label_index)

        pred_cont = torch.sigmoid(h).cpu().detach().numpy()
        label = test_snap.edge_label.cpu().detach().numpy()
        avgpr_score = average_precision_score(label, pred_cont)

        snap = copy.deepcopy(test_snap)

        print(f'test snap {i} AUPRC: {avgpr_score}')
        avgpr_test.append(avgpr_score)

    print(f'AUPRC over test set: {sum(avgpr_test)/len(test_data)}')
    return avgpr_test

def roland_nodeclf_test_streaming(model, dataset, dataset_str, device='cpu'):
    model.eval()
    model.to(device)
    _, val_data, test_data = train_val_test_split(dataset, dataset_str)
    for i in range(len(val_data)):
        snap = copy.deepcopy(val_data[i])
        if snap.x is None:
            snap.x = torch.ones(snap.num_nodes,1)
        snap.edge_label_index = torch.tensor([[0],[0]]).int()
        snap.to(device)
        if i == 0:
            h, emb = model(snap.x, snap.edge_index, edge_weight = snap.edge_attr, isnap=i)
        else:
            h, emb = model(snap.x, snap.edge_index, edge_weight= snap.edge_attr, previous_embeddings=emb)

    f1_test = []
    for i in range(len(test_data)):
        test_snap = copy.deepcopy(test_data[i])
        if test_snap.x is None:
            test_snap.x = torch.ones(test_snap.num_nodes, 1)
        split = RandomNodeSplit(num_val=0.0, num_test=0.25)
        test_snap = split(test_snap)
        test_snap.to(device)
        h, emb = model(snap.x, snap.edge_index, edge_weight=test_snap.edge_attr, previous_embeddings=emb)

        pred = h[test_snap.test_mask].argmax(dim=1).cpu().detach().numpy()
        label = test_snap.y[test_snap.test_mask].cpu().detach().numpy()
        f1_score_clf = f1_score(label, pred, average='micro')

        snap = copy.deepcopy(test_snap)

        print(f'test snap {i} F1: {f1_score_clf}')
        f1_test.append(f1_score_clf)

    print(f'F1 over test set: {sum(f1_test)/len(test_data)}')
    return f1_test

def roland_test_streaming(model, dataset, dataset_str, device='cpu'):
    model.eval()
    model.to(device)
    _, val_data, test_data = train_val_test_split(dataset, dataset_str)
    for i in range(len(val_data)):
        snap = copy.deepcopy(val_data[i])
        if snap.x is None:
            snap.x = torch.ones(snap.num_nodes,1)
        snap.edge_label_index = torch.tensor([[0],[0]]).int()
        snap.to(device)
        if i == 0:
            h, emb, _ = model(snap.x, snap.edge_index, snap.edge_attr, snap.edge_label_index, isnap=i, training=False)
        else:
            h, emb, _ = model(snap.x, snap.edge_index, snap.edge_attr, snap.edge_label_index, previous_embeddings=emb, training=False)

    avgpr_test = []
    for i in range(len(test_data)):
        test_snap = copy.deepcopy(test_data[i])
        if test_snap.x is None:
            test_snap.x = torch.ones(test_snap.num_nodes, 1)
        future_neg_edge_index = negative_sampling(
            edge_index=test_snap.edge_index, #positive edges
            num_nodes=test_snap.num_nodes, # number of nodes
            num_neg_samples=test_snap.edge_index.size(1)) # number of neg_sample equal to number of pos_edges
        #edge index ok, edge_label concat, edge_label_index concat
        num_pos_edge = test_snap.edge_index.size(1)
        test_snap.edge_label = torch.Tensor(np.array([1 for i in range(num_pos_edge)] + [0 for i in range(len(future_neg_edge_index[0]))]))
        test_snap.edge_label_index = torch.cat([test_snap.edge_index, future_neg_edge_index], dim=-1)
        test_snap.to(device)
        h, emb , _ = model(snap.x, snap.edge_index, snap.edge_attr, test_snap.edge_label_index, previous_embeddings=emb)

        pred_cont = torch.sigmoid(h).cpu().detach().numpy()
        label = test_snap.edge_label.cpu().detach().numpy()
        avgpr_score = average_precision_score(label, pred_cont)

        snap = copy.deepcopy(test_snap)

        print(f'test snap {i} AUPRC: {avgpr_score}')
        avgpr_test.append(avgpr_score)

    print(f'AUPRC over test set: {sum(avgpr_test)/len(test_data)}')
    return avgpr_test

def roland_inference(model, dataset, dataset_str, device='cpu'):
    """
    Link prediction inference on TRAIN snapshots only.

    Same signature as roland_test_streaming.
    No training is performed.
    Computes AUPRC on train_data using positive edges + sampled negative edges.
    """

    import copy
    import torch
    import numpy as np
    from torch_geometric.utils import negative_sampling
    from sklearn.metrics import average_precision_score

    model.eval()
    model.to(device)

    train_data, _, _ = train_val_test_split(dataset, dataset_str)

    avgpr_train = []
    emb = None
    snap = None

    with torch.no_grad():
        for i in range(len(train_data)):
            train_snap = copy.deepcopy(train_data[i])

            if not hasattr(train_snap, 'x') or train_snap.x is None:
                train_snap.x = torch.ones(train_snap.num_nodes, 1)

            future_neg_edge_index = negative_sampling(
                edge_index=train_snap.edge_index,
                num_nodes=train_snap.num_nodes,
                num_neg_samples=train_snap.edge_index.size(1)
            )

            num_pos_edge = train_snap.edge_index.size(1)

            train_snap.edge_label = torch.tensor(
                [1] * num_pos_edge + [0] * future_neg_edge_index.size(1),
                dtype=torch.float
            )

            train_snap.edge_label_index = torch.cat(
                [train_snap.edge_index, future_neg_edge_index],
                dim=-1
            )

            train_snap.to(device)

            if i == 0:
                h, emb, _ = model(
                    train_snap.x,
                    train_snap.edge_index,
                    train_snap.edge_attr,
                    train_snap.edge_label_index,
                    isnap=i,
                    training=False
                )
            else:
                h, emb, _ = model(
                    snap.x,
                    snap.edge_index,
                    snap.edge_attr,
                    train_snap.edge_label_index,
                    previous_embeddings=emb,
                    training=False
                )

            pred_cont = torch.sigmoid(h).cpu().detach().numpy()
            label = train_snap.edge_label.cpu().detach().numpy()

            avgpr_score = average_precision_score(label, pred_cont)

            snap = copy.deepcopy(train_snap)

            print(f'train snap {i} AUPRC: {avgpr_score}')
            avgpr_train.append(avgpr_score)

    if len(avgpr_train) > 0:
        print(f'AUPRC over train inference: {sum(avgpr_train) / len(avgpr_train)}')
    else:
        print('No train snapshots evaluated.')

    return avgpr_train

def eval_edgebank(test_data, historical_edges_set):
    """
    Predict 1 if edge exists in historical_edges_set, else 0.
    """
    edge_label_index = test_data.edge_label_index.t().tolist()
    y_true = test_data.edge_label.cpu().numpy()

    y_pred = []
    for u, v in edge_label_index:
        if (u, v) in historical_edges_set:
            y_pred.append(1)
        else:
            y_pred.append(0)

    y_pred = np.array(y_pred)

    auprc = average_precision_score(y_true, y_pred)
    return {"auprc": auprc}

def test_edgebank(dataset_str, dataset_name, ns='random', new_edges_only=False):
    """
    EdgeBank baseline for future link prediction.
    """

    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)
    num_snap = len(snapshots)

    eval_singles = []
    edgebank_avgpr_test_singles = []

    historical_edges_set = set()

    for i in range(num_snap):
        print(f"Snapshot: {i}")

        # ✅ Usa funzione condivisa per costruire snapshot + test
        snapshot, _, _, test_data = build_snapshot_split(
            snapshots,
            dataset,
            dataset_str,
            i,
            ns,
            historical_edges_set,
            new_edges_only=new_edges_only
        )

        snapshot_edges = set(map(tuple, snapshot.edge_index.t().tolist()))
        historical_edges_set |= snapshot_edges

        # Evaluate EdgeBank
        eval_test = eval_edgebank(test_data, historical_edges_set)
        auprc = eval_test["auprc"]

        print(f"\tEdgeBank AUPRC Test: {auprc}")

        edgebank_avgpr_test_singles.append(auprc)
        eval_singles.append(eval_test)

        # 🔹 Update memory AFTER evaluation
        snapshot_edges = set(map(tuple, snapshot.edge_index.t().tolist()))
        historical_edges_set |= snapshot_edges

    edgebank_avgpr_test_all = (
        sum(edgebank_avgpr_test_singles) / len(edgebank_avgpr_test_singles)
    )

    print(f"EdgeBank AUPRC over time (training): Test: {edgebank_avgpr_test_all}")

    return eval_singles

def test_edgecopy(dataset_str, dataset_name, ns='random', new_edges_only=False):
    """
    EdgeCopy memorization baseline for future link prediction.

    Behavior:
    - For the first 12 snapshots, it acts like EdgeBank:
      predicts 1 if an edge has appeared in previous snapshots.
    - For snapshots >= 12, it acts as a same-phase snapshot-copy baseline:
      snapshot 12 copies snapshot 0,
      snapshot 13 copies snapshot 1,
      ...
      snapshot 23 copies snapshot 11.
    """

    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)
    num_snap = len(snapshots)

    eval_singles = []
    edgecopy_avgpr_test_singles = []

    historical_edges_set = set()
    snapshot_edges_memory = []

    for i in range(num_snap):
        print(f"Snapshot: {i}")

        snapshot, _, _, test_data = build_snapshot_split(
            snapshots,
            dataset,
            dataset_str,
            i,
            ns,
            historical_edges_set,
            new_edges_only=new_edges_only
        )

        snapshot_edges = set(map(tuple, snapshot.edge_index.t().tolist()))

        if i < 12:
            prediction_edges_set = historical_edges_set
        else:
            copied_snapshot_idx = i - 12
            prediction_edges_set = snapshot_edges_memory[copied_snapshot_idx]

        eval_test = eval_edgebank(test_data, prediction_edges_set)
        auprc = eval_test["auprc"]

        print(f"\tEdgeCopy AUPRC Test: {auprc}")

        edgecopy_avgpr_test_singles.append(auprc)
        eval_singles.append(eval_test)

        snapshot_edges_memory.append(snapshot_edges)
        historical_edges_set |= snapshot_edges

    edgecopy_avgpr_test_all = (
        sum(edgecopy_avgpr_test_singles) / len(edgecopy_avgpr_test_singles)
    )

    print(f"EdgeCopy AUPRC over time (training): Test: {edgecopy_avgpr_test_all}")

    return eval_singles

def train_dygformer(model_str, dataset_str, dataset_name,
                    ns='random', new_edges_only=False, device='cpu'):
    """
    Train and evaluate DyGFormer in the live update setting.
    Uses the shared live-training loop because Dygformer follows the
    standard forward API:
        model(x, edge_index, edge_label_index, edge_attr)
    """

    model = load_model(model_str, dataset_str)

    return train_live_model(
        model,
        model_name="dygformer",
        dataset_str=dataset_str,
        dataset_name=dataset_name,
        ns=ns,
        new_edges_only=new_edges_only,
        device=device
    )

