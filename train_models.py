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


lrs = {
    'bitcoinotc': 0.01,
    'reddit-title': 0.085,
    'email-eu': 1e-3,
    'ppi': 0.01,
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


def train_evolvegcn(model_str, dataset_str, dataset_name, ns='random', device='cpu'):
    """
        Train EvolveGCN model in the live-update setting from the first snapshot until the last train set one.
    """
    evo = load_model(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)
    num_snap = len(snapshots) 
    
    eval_singles = []
    evo_avgpr_test_singles = []
    
    evopt = torch.optim.Adam(params=evo.parameters(), lr=lrs[dataset_str])
    evo.reset_parameters()

    historical_edges_set = set()
    
    for i in range(num_snap):
        #CREATE TRAIN + VAL + TEST SET FOR THE CURRENT SNAP
        snapshot = copy.deepcopy(snapshots[i])
        if snapshot.x is None:
            snapshot.x = torch.ones(snapshot.num_nodes,1)
        num_current_edges = len(snapshot.edge_index[0])
        transform = RandomLinkSplit(num_val=0.0,num_test=0.25)
        train_data, _, val_data = transform(snapshot)
        test_data = copy.deepcopy(snapshots[i+1]) if i!=(num_snap-1) else dataset[dataset_split_point[dataset_str]['train_split']]
        num_pos_edge = test_data.edge_index.size(1)
        if ns == 'random':
            future_neg_edge_index = negative_sampling(
                edge_index=test_data.edge_index,
                num_nodes=test_data.num_nodes,
                num_neg_samples=num_pos_edge
            )

        elif ns == 'historical':
            current_edges = set(map(tuple, test_data.edge_index.t().tolist()))
            historical_neg = [e for e in historical_edges_set if e not in current_edges]

            if len(historical_neg) > num_pos_edge:
                historical_neg = random.sample(historical_neg, num_pos_edge)

            if len(historical_neg) == 0:
                future_neg_edge_index = negative_sampling(
                    edge_index=test_data.edge_index,
                    num_nodes=test_data.num_nodes,
                    num_neg_samples=num_pos_edge
                )
            else:
                future_neg_edge_index = torch.tensor(historical_neg, dtype=torch.long).t()

        elif ns == 'active':
            future_neg_edge_index = active_negative_sampling(
                edge_index=test_data.edge_index,
                num_neg_samples=num_pos_edge
            )

        else:
            raise ValueError(f"Unknown negative sampling strategy: {ns}")
        #edge index ok, edge_label concat, edge_label_index concat
        test_data.edge_label = torch.Tensor(np.array([1 for i in range(num_pos_edge)] + [0 for i in range(len(future_neg_edge_index[0]))]))
        test_data.edge_label_index = torch.cat([test_data.edge_index, future_neg_edge_index], dim=-1)
        
        #TRAIN AND TEST THE MODELS FOR THE CURRENT SNAP
        evo, eval_test, evopt =\
            ev_train_single_snapshot(evo, snapshot, dataset_str, train_data, val_data, test_data, evopt, device=device)
        
        #SAVE AND DISPLAY EVALUATION
        evo_avgpr_test = eval_test['auprc']
        print(f'Snapshot: {i}\n')
        print(f'\tEvolveGCN AUPRC Test: {evo_avgpr_test}')
        evo_avgpr_test_singles.append(evo_avgpr_test)
        eval_singles.append(eval_test)
        
    evo_avgpr_test_all = sum(evo_avgpr_test_singles)/len(evo_avgpr_test_singles)
    
    print(f'EvolveGCN AUPRC over time (training): Test: {evo_avgpr_test_all}')
    
    return evo, eval_singles

def train_gnca(model_str, dataset_str, dataset_name, ns='random', device='cpu'):
    """
        Train GCN model in the live-update setting from the first snapshot until the last train set one.
    """
    gnca = load_model(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)
    num_snap = len(snapshots) 
    
    eval_singles = []
    gnca_avgpr_test_singles = []

    gncaopt = torch.optim.Adam(params=gnca.parameters(), lr=lrs[dataset_str])
    gnca.reset_parameters()

    historical_edges_set = set()
    
    for i in range(num_snap):
        #CREATE TRAIN + VAL + TEST SET FOR THE CURRENT SNAP
        snapshot = copy.deepcopy(snapshots[i])
        if snapshot.x is None:
            snapshot.x = torch.ones(snapshot.num_nodes,1)
        num_current_edges = len(snapshot.edge_index[0])
        transform = RandomLinkSplit(num_val=0.0,num_test=0.25)
        train_data, _, val_data = transform(snapshot)
        test_data = copy.deepcopy(snapshots[i+1]) if i!=(num_snap-1) else dataset[dataset_split_point[dataset_str]['train_split']]
        num_pos_edge = test_data.edge_index.size(1)
        if ns == 'random':
            future_neg_edge_index = negative_sampling(
                edge_index=test_data.edge_index,
                num_nodes=test_data.num_nodes,
                num_neg_samples=num_pos_edge
            )

        elif ns == 'historical':
            current_edges = set(map(tuple, test_data.edge_index.t().tolist()))
            historical_neg = [e for e in historical_edges_set if e not in current_edges]

            if len(historical_neg) > num_pos_edge:
                historical_neg = random.sample(historical_neg, num_pos_edge)

            if len(historical_neg) == 0:
                future_neg_edge_index = negative_sampling(
                    edge_index=test_data.edge_index,
                    num_nodes=test_data.num_nodes,
                    num_neg_samples=num_pos_edge
                )
            else:
                future_neg_edge_index = torch.tensor(historical_neg, dtype=torch.long).t()

        elif ns == 'active':
            future_neg_edge_index = active_negative_sampling(
                edge_index=test_data.edge_index,
                num_neg_samples=num_pos_edge
            )

        else:
            raise ValueError(f"Unknown negative sampling strategy: {ns}")
        #edge index ok, edge_label concat, edge_label_index concat
        test_data.edge_label = torch.Tensor(np.array([1 for i in range(num_pos_edge)] + [0 for i in range(len(future_neg_edge_index[0]))]))
        test_data.edge_label_index = torch.cat([test_data.edge_index, future_neg_edge_index], dim=-1)
        
        #TRAIN AND TEST THE MODELS FOR THE CURRENT SNAP
        gnca, eval_test, gncaopt =\
            ev_train_single_snapshot(gnca, snapshot, dataset_str, train_data, val_data, test_data, gncaopt, device=device)
        
        #SAVE AND DISPLAY EVALUATION
        gnca_avgpr_test = eval_test['auprc']
        print(f'Snapshot: {i}\n')
        print(f'\tGNCA AUPRC Test: {gnca_avgpr_test}')
        gnca_avgpr_test_singles.append(gnca_avgpr_test)
        
        eval_singles.append(eval_test)
        
    gnca_avgpr_test_all = sum(gnca_avgpr_test_singles)/len(gnca_avgpr_test_singles)
    
    print(f'GNCA AUPRC over time (training): Test: {gnca_avgpr_test_all}')
    
    return gnca, eval_singles

def train_gcrngru(model_str, dataset_str, dataset_name, ns='random', device='cpu'):
    """
        Train GCRNGRU model in the live-update setting from the first snapshot until the last train set one.
    """
    gcgru = load_model(model_str, dataset_str)
    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)
    num_snap = len(snapshots) 
    
    eval_singles = []
    gcgru_avgpr_test_singles = []
    
    gcgruopt = torch.optim.Adam(params=gcgru.parameters(), lr=lrs[dataset_str])
    gcgru.reset_parameters()

    historical_edges_set = set()
    
    for i in range(num_snap):
         #CREATE TRAIN + VAL + TEST SET FOR THE CURRENT SNAP
        snapshot = copy.deepcopy(snapshots[i])
        if snapshot.x is None:
            snapshot.x = torch.ones(snapshot.num_nodes,1)
        num_current_edges = len(snapshot.edge_index[0])
        transform = RandomLinkSplit(num_val=0.0,num_test=0.25)
        train_data, _, val_data = transform(snapshot)
        test_data = copy.deepcopy(snapshots[i+1]) if i!=(num_snap-1) else dataset[dataset_split_point[dataset_str]['train_split']]
        num_pos_edge = test_data.edge_index.size(1)
        if ns == 'random':
            future_neg_edge_index = negative_sampling(
                edge_index=test_data.edge_index,
                num_nodes=test_data.num_nodes,
                num_neg_samples=num_pos_edge
            )

        elif ns == 'historical':
            current_edges = set(map(tuple, test_data.edge_index.t().tolist()))
            historical_neg = [e for e in historical_edges_set if e not in current_edges]

            if len(historical_neg) > num_pos_edge:
                historical_neg = random.sample(historical_neg, num_pos_edge)

            if len(historical_neg) == 0:
                future_neg_edge_index = negative_sampling(
                    edge_index=test_data.edge_index,
                    num_nodes=test_data.num_nodes,
                    num_neg_samples=num_pos_edge
                )
            else:
                future_neg_edge_index = torch.tensor(historical_neg, dtype=torch.long).t()

        elif ns == 'active':
            future_neg_edge_index = active_negative_sampling(
                edge_index=test_data.edge_index,
                num_neg_samples=num_pos_edge
            )

        else:
            raise ValueError(f"Unknown negative sampling strategy: {ns}")
        #edge index ok, edge_label concat, edge_label_index concat
        num_pos_edge = test_data.edge_index.size(1)
        test_data.edge_label = torch.Tensor(np.array([1 for i in range(num_pos_edge)] + [0 for i in range(len(future_neg_edge_index[0]))]))
        test_data.edge_label_index = torch.cat([test_data.edge_index, future_neg_edge_index], dim=-1)
        
        #TRAIN AND TEST THE MODELS FOR THE CURRENT SNAP
        gcgru, eval_test, gcgruopt =\
            ev_train_single_snapshot(gcgru, snapshot, dataset_str, train_data, val_data, test_data, gcgruopt, device=device)
        
        #SAVE AND DISPLAY EVALUATION
        gcgru_avgpr_test = eval_test['auprc']
        print(f'Snapshot: {i}\n')
        print(f'\tGCRN-GRU AUPRC Test: {gcgru_avgpr_test}')
        gcgru_avgpr_test_singles.append(gcgru_avgpr_test)
        eval_singles.append(eval_test)
        
    gcgru_avgpr_test_all = sum(gcgru_avgpr_test_singles)/len(gcgru_avgpr_test_singles)
    
    print(f'EvolveGCN AUPRC over time (training): Test: {gcgru_avgpr_test_all}')
    
    return gcgru, eval_singles

def train_roland(model_str, dataset_str, dataset_name, ns='random', device='cpu'):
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
    last_embeddings = [torch.Tensor([[0 for i in range(hidden_dim)] for j in range(num_nodes)]),\
                                    torch.Tensor([[0 for i in range(hidden_dim)] for j in range(num_nodes)])]
    
    historical_edges_set = set()  # per salvare tutti gli edge passati

    for i in range(num_snap):
        #CREATE TRAIN + VAL + TEST SET FOR THE CURRENT SNAP
        snapshot = copy.deepcopy(snapshots[i])
        if snapshot.x is None:
            snapshot.x = torch.ones(snapshot.num_nodes,1)
        num_current_edges = len(snapshot.edge_index[0])
        transform = RandomLinkSplit(num_val=0.0,num_test=0.25)
        train_data, _, val_data = transform(snapshot)
        test_data = copy.deepcopy(snapshots[i+1]) if i!=(num_snap-1) else dataset[dataset_split_point[dataset_str]['train_split']]
        num_pos_edge = test_data.edge_index.size(1)
        if ns == 'random':
            future_neg_edge_index = negative_sampling(
                edge_index=test_data.edge_index,
                num_nodes=test_data.num_nodes,
                num_neg_samples=num_pos_edge
            )

        elif ns == 'historical':
            current_edges = set(map(tuple, test_data.edge_index.t().tolist()))
            historical_neg = [e for e in historical_edges_set if e not in current_edges]

            if len(historical_neg) > num_pos_edge:
                historical_neg = random.sample(historical_neg, num_pos_edge)

            if len(historical_neg) == 0:
                future_neg_edge_index = negative_sampling(
                    edge_index=test_data.edge_index,
                    num_nodes=test_data.num_nodes,
                    num_neg_samples=num_pos_edge
                )
            else:
                future_neg_edge_index = torch.tensor(historical_neg, dtype=torch.long).t()

        elif ns == 'active':
            future_neg_edge_index = active_negative_sampling(
                edge_index=test_data.edge_index,
                num_neg_samples=num_pos_edge
            )

        else:
            raise ValueError(f"Unknown negative sampling strategy: {ns}")
        
        #edge index ok, edge_label concat, edge_label_index concat

        num_pos_edge = test_data.edge_index.size(1)
        test_data.edge_label = torch.Tensor(np.array([1 for i in range(num_pos_edge)] + [0 for i in range(len(future_neg_edge_index[0]))]))
        test_data.edge_label_index = torch.cat([test_data.edge_index, future_neg_edge_index], dim=-1)

        
        #TRAIN AND TEST THE MODEL FOR THE CURRENT SNAP
        roland, rolopt, eval_test, last_embeddings =\
            roland_train_single_snapshot(roland, snapshot, dataset_str, train_data, val_data, test_data, i,\
                                  last_embeddings, rolopt, device)
        
        
        #SAVE AND DISPLAY EVALUATION
        avgpr_test = eval_test['auprc']
        print(f'Snapshot: {i}\n\tROLAND AVGPR Test: {avgpr_test}')
        avgpr_test_singles.append(avgpr_test)
        eval_singles.append(eval_test)
        
    avgpr_test_all = sum(avgpr_test_singles)/len(avgpr_test_singles)
    
    print(f'ROLAND AVGPR over time Test: {avgpr_test_all}')
    
    return roland, eval_singles

def train_roland_mem(model_str, dataset_str, dataset_name, ns='random', device='cpu'):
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
    last_embeddings = [torch.Tensor([[0 for i in range(hidden_dim)] for j in range(num_nodes)]),\
                                    torch.Tensor([[0 for i in range(hidden_dim)] for j in range(num_nodes)])]
    
    historical_edges_set = set()  # per salvare tutti gli edge passati

    for i in range(num_snap):
        #CREATE TRAIN + VAL + TEST SET FOR THE CURRENT SNAP
        snapshot = copy.deepcopy(snapshots[i])
        if snapshot.x is None:
            snapshot.x = torch.ones(snapshot.num_nodes,1)
        num_current_edges = len(snapshot.edge_index[0])
        transform = RandomLinkSplit(num_val=0.0,num_test=0.25)
        train_data, _, val_data = transform(snapshot)
        test_data = copy.deepcopy(snapshots[i+1]) if i!=(num_snap-1) else dataset[dataset_split_point[dataset_str]['train_split']]
        num_pos_edge = test_data.edge_index.size(1)
        if ns == 'random':
            future_neg_edge_index = negative_sampling(
                edge_index=test_data.edge_index,
                num_nodes=test_data.num_nodes,
                num_neg_samples=num_pos_edge
            )

        elif ns == 'historical':
            current_edges = set(map(tuple, test_data.edge_index.t().tolist()))
            historical_neg = [e for e in historical_edges_set if e not in current_edges]

            if len(historical_neg) > num_pos_edge:
                historical_neg = random.sample(historical_neg, num_pos_edge)

            if len(historical_neg) == 0:
                future_neg_edge_index = negative_sampling(
                    edge_index=test_data.edge_index,
                    num_nodes=test_data.num_nodes,
                    num_neg_samples=num_pos_edge
                )
            else:
                future_neg_edge_index = torch.tensor(historical_neg, dtype=torch.long).t()

        elif ns == 'active':
            future_neg_edge_index = active_negative_sampling(
                edge_index=test_data.edge_index,
                num_neg_samples=num_pos_edge
            )

        else:
            raise ValueError(f"Unknown negative sampling strategy: {ns}")
        
        #edge index ok, edge_label concat, edge_label_index concat

        num_pos_edge = test_data.edge_index.size(1)
        test_data.edge_label = torch.Tensor(np.array([1 for i in range(num_pos_edge)] + [0 for i in range(len(future_neg_edge_index[0]))]))
        test_data.edge_label_index = torch.cat([test_data.edge_index, future_neg_edge_index], dim=-1)

        
        #TRAIN AND TEST THE MODEL FOR THE CURRENT SNAP
        roland, rolopt, eval_test, last_embeddings =\
            roland_train_single_snapshot(roland, snapshot, dataset_str, train_data, val_data, test_data, i,\
                                  last_embeddings, rolopt, device)
        
        
        #SAVE AND DISPLAY EVALUATION
        avgpr_test = eval_test['auprc']
        print(f'Snapshot: {i}\n\tROLAND AVGPR Test: {avgpr_test}')
        avgpr_test_singles.append(avgpr_test)
        eval_singles.append(eval_test)
        
    avgpr_test_all = sum(avgpr_test_singles)/len(avgpr_test_singles)
    
    print(f'ROLAND AVGPR over time Test: {avgpr_test_all}')
    
    return roland, eval_singles

def train_nodeclf_roland(model_str, dataset_str, device='cpu'):
    """
        Train and evaluate ROLAND in the live update setting for node clf task
    """

    roland = load_model(model_str+"_node", dataset_str)
    dataset = load_dataset(dataset_str)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)
    
    f1_test_singles = []
    
    rolopt = torch.optim.Adam(params=roland.parameters(), lr=lrs[dataset_str])
    roland.reset_parameters()

    
    num_snap = len(snapshots)
    input_channels = dataset_dim[dataset_str]['input_dim']
    num_nodes = snapshots[0].num_nodes
    hidden_dim = dataset_dim[dataset_str]['hidden_dim']
    last_embeddings = [torch.Tensor([[0 for i in range(hidden_dim)] for j in range(num_nodes)]),\
                                    torch.Tensor([[0 for i in range(hidden_dim)] for j in range(num_nodes)])]
    
    for i in range(num_snap):
        #CREATE TRAIN + VAL + TEST SET FOR THE CURRENT SNAP
        snapshot = copy.deepcopy(snapshots[i])
        if snapshot.x is None:
            snapshot.x = torch.ones(snapshot.num_nodes,1)
        num_current_edges = len(snapshot.edge_index[0])
        transform = RandomNodeSplit(num_val=0.0,num_test=0.25)
        train_data = transform(snapshot)
        #test_data = copy.deepcopy(snapshots[i+1]) if i!=(num_snap-1) else dataset[dataset_split_point[dataset_str]['train_split']]
        
        #TRAIN AND TEST THE MODEL FOR THE CURRENT SNAP
        roland, rolopt, f1_test, last_embeddings =\
            roland_nodeclf_train_single_snapshot(roland, snapshot, dataset_str, train_data, i, last_embeddings, rolopt, device)
        
        #SAVE AND DISPLAY EVALUATION
        print(f'Snapshot: {i}\n\tROLAND F1 Test: {f1_test}')
        f1_test_singles.append(f1_test)
        
    f1_test_all = sum(f1_test_singles)/len(f1_test_singles)
    
    print(f'ROLAND F1 over time Test: {f1_test_all}')
    
    return roland, f1_test_singles

epochs = {
    'bitcoinotc': 500,
    'reddit-title': 500,
    'email-eu': 1000,
    'ppi': 1000,
    'montevideobus': 1000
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

def roland_nodeclf_train_single_snapshot(model, data, dataset_str, train_data, isnap,\
                          last_embeddings, optimizer, device='cpu', verbose=False):
    
    f1_val_max = 0
    best_model = model
    train_data = train_data.to(device)
    best_epoch = -1
    
    tol = 5e-2

    num_epochs = epochs[dataset_str]

    model.to(device)
    train_data.to(device)
    for tnsr in last_embeddings:
        tnsr.to(device)

    train_mask, test_mask = train_data.train_mask, train_data.test_mask
    
    for epoch in range(num_epochs):
        model.train()
        ## Note
        ## 1. Zero grad the optimizer
        ## 2. Compute loss and backpropagate
        ## 3. Update the model parameters
        optimizer.zero_grad()

        pred,\
        current_embeddings =\
            model(train_data.x, train_data.edge_index, edge_weight= train_data.edge_attr,\
                  isnap=isnap, previous_embeddings = last_embeddings)
        loss = model.loss(pred[train_mask], train_data.y[train_mask]) #loss to fine tune on current snapshot
        loss.backward(retain_graph=True)  # Derive gradients.
        optimizer.step()  # Update parameters based on gradients.

        ##########################################

        log = 'Epoch: {:03d}\n AVGPR Train: {:.4f}, Val: {:.4f}, Test: {:.4f}\n MRR Train: {:.4f}, Val: {:.4f}, Test: {:.4f}\n F1-Score Train: {:.4f}, Val: {:.4f}, Test: {:.4f}\n Loss: {}'
        f1_score_val  = roland_nodeclf_test_live(model, train_data, isnap, device)
        
        if f1_val_max-tol <= f1_score_val:
            f1_val_max = f1_score_val
            best_epoch = epoch
            best_current_embeddings = current_embeddings
            best_model = model
        else:
            break
            
    if verbose:
        print(f'Best Epoch: {best_epoch}')
    #print(f'Best Epoch: {best_epoch}')
    
    return best_model, optimizer, f1_val_max, best_current_embeddings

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
            h, emb, _ = model(snap.x, snap.edge_index, snap.edge_label_index, isnap=i, training=False)
        else:
            h, emb, _ = model(snap.x, snap.edge_index, snap.edge_label_index, previous_embeddings=emb, training=False)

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
        h, emb = model(snap.x, snap.edge_index, test_snap.edge_label_index, previous_embeddings=emb)

        pred_cont = torch.sigmoid(h).cpu().detach().numpy()
        label = test_snap.edge_label.cpu().detach().numpy()
        avgpr_score = average_precision_score(label, pred_cont)

        snap = copy.deepcopy(test_snap)

        print(f'test snap {i} AUPRC: {avgpr_score}')
        avgpr_test.append(avgpr_score)

    print(f'AUPRC over test set: {sum(avgpr_test)/len(test_data)}')
    return avgpr_test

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

def test_edgebank(dataset_str, dataset_name, ns='random'):
    """
    EdgeBank baseline for future link prediction.
    """
    dataset = load_dataset(dataset_str, dataset_name)
    snapshots, _, _ = train_val_test_split(dataset, dataset_str)
    num_snap = len(snapshots)

    eval_singles = []
    edgebank_avgpr_test_singles = []

    # Store all historical edges
    historical_edges_set = set()

    for i in range(num_snap):
        print(f"Snapshot: {i}")

        # Current snapshot (used only to update memory)
        snapshot = copy.deepcopy(snapshots[i])

        # Future snapshot = test
        if i != (num_snap - 1):
            test_data = copy.deepcopy(snapshots[i + 1])
        else:
            test_data = dataset[dataset_split_point[dataset_str]['train_split']]

        num_pos_edge = test_data.edge_index.size(1)

        # Negative sampling (same logic as GNCA)
        if ns == 'random':
            future_neg_edge_index = negative_sampling(
                edge_index=test_data.edge_index,
                num_nodes=test_data.num_nodes,
                num_neg_samples=num_pos_edge
            )

        elif ns == 'historical':
            current_edges = set(map(tuple, test_data.edge_index.t().tolist()))
            historical_neg = [e for e in historical_edges_set if e not in current_edges]

            if len(historical_neg) > num_pos_edge:
                historical_neg = random.sample(historical_neg, num_pos_edge)

            if len(historical_neg) == 0:
                future_neg_edge_index = negative_sampling(
                    edge_index=test_data.edge_index,
                    num_nodes=test_data.num_nodes,
                    num_neg_samples=num_pos_edge
                )
            else:
                future_neg_edge_index = torch.tensor(historical_neg, dtype=torch.long).t()
        elif ns == 'active': 
            future_neg_edge_index = active_negative_sampling( edge_index=test_data.edge_index, num_neg_samples=num_pos_edge )
        else:
            raise ValueError(f"Unknown negative sampling strategy: {ns}")

        # Build test labels
        test_data.edge_label = torch.tensor(
            [1] * num_pos_edge + [0] * future_neg_edge_index.size(1),
            dtype=torch.float
        )

        test_data.edge_label_index = torch.cat(
            [test_data.edge_index, future_neg_edge_index],
            dim=-1
        )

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
