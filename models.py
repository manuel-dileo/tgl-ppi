import torch
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss, GRUCell, CrossEntropyLoss
from torch_geometric.data import Data

import torch_geometric.transforms as T
from torch_geometric.nn import GCNConv,SAGEConv,GATv2Conv, GINConv, Linear, GATConv, GraphConv

import torch
import numpy as np

from torch_geometric_temporal.nn.recurrent import GConvGRU,  EvolveGCNH, EvolveGCNO
import torch.nn as nn

from collections import defaultdict

dataset_dim = {
    'bitcoinotc': {
        'input_dim': 1,
        'hidden_dim': 100
    },
    'reddit-title': {
        'input_dim': 1,
        'hidden_dim': 152,
    },
    'email-eu': {
        'input_dim': 1,
        'hidden_dim': 128
    },
    'ppi':{
        'input_dim': 1,
        'hidden_dim': 2
    },
    'montevideobus':{
        'input_dim': 4,
        'hidden_dim': 128
    }
}

def load_model(model_str, dataset):
    emb = None
    if model_str == 'evolvegcn':
        model = EvolveGCN(input_dim = dataset_dim[dataset]['input_dim'], hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'gcrngru':
        model = GCRNGRU(input_dim = dataset_dim[dataset]['input_dim'], hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'gnca':
        model = GNCA(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'roland':
        model = ROLAND(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'rolandmem':
        model = ROLANDMEM(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'])
    elif model_str == 'roland_node':
        model = NodeROLAND(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'])
    return model

def save_trained_model(model, model_str, dataset_str, dataset_name, ns):
    if model_str == 'roland': 
        torch.save(model.get_memory(), f'trained_models/{model_str}_{dataset_str}_{dataset_name}_{ns}_mem.pt')
    torch.save(model.state_dict(), f'trained_models/{model_str}_{dataset_str}_{dataset_name}_{ns}.pt')

def load_trained_model(model_str, path_param, dataset_str, dataset_name, ns):
    model = load_model(model_str, dataset_str)
    model.load_state_dict(torch.load(path_param, weights_only=False))
    memory = None
    if 'roland' in model_str:
        memory = torch.load(f'trained_models/{model_str}_{dataset_str}_{dataset_name}_{ns}_mem.pt')
        model.set_memory(memory)
    return model

class EvolveGCN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=128, loss_fn=BCEWithLogitsLoss):
        super(EvolveGCN, self).__init__()
        self.pre = torch.nn.Linear(input_dim,hidden_dim)
        self.evolve = EvolveGCNO(hidden_dim)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, 2)
        #self.post = torch.nn.Linear(hidden_dim, 2)
        
        self.loss_fn = loss_fn()
        self.memory = None
        
    def reset_parameters(self):
        self.post.reset_parameters()

    def forward(self, x, edge_index, edge_label_index, edge_attr, *args, **kwargs):
        h = self.pre(x.float())
        h = self.evolve(h, edge_index, edge_attr)
        h = F.relu(h)
        
        #HADAMARD MLP
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst) #hadamard product
        h = self.mlp1(h_hadamard.float())
        h = h.relu()
        h = self.post(h.float())
        h = torch.sum(h.clone(), dim=-1).clone()
        
        return h

    def node_embed(self, x, edge_index, node_index):
        #Method used by PGExplainer to create its input features
        h = self.pre(x.float())
        h = self.evolve(h, edge_index)
        h = F.relu(h)
        h = h[node_index]
        return h
    
    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)

class GCRNGRU(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=128, loss_fn=BCEWithLogitsLoss):
        super(GCRNGRU, self).__init__()
        self.pre = torch.nn.Linear(input_dim,hidden_dim)
        self.evolve = GConvGRU(hidden_dim, hidden_dim, 2)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, 2)
        
        self.loss_fn = loss_fn()
        
    def reset_parameters(self):
        self.pre.reset_parameters()
        self.mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(self, x, edge_index, edge_label_index, edge_attr, *args, **kwargs):
        h = self.pre(x.float())
        h = self.evolve(h.float(), edge_index.long(), edge_attr)
        h = F.relu(h)
        
        #HADAMARD MLP
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst) #hadamard product
        h = self.mlp1(h_hadamard.float())
        h = h.relu()
        h = self.post(h.float())
        h = self.post(h_hadamard.float())
        h = torch.sum(h.clone(), dim=-1).clone()
        
        return h.float()

    def node_embed(self, x, edge_index, node_index):
        h = self.pre(x.float())
        h = self.evolve(h.double(), edge_index)
        h = F.relu(h)
        h = h[node_index]
        return h.float()
    
    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)

class NodeROLAND(torch.nn.Module):
    def __init__(self, input_dim, num_gnn_layers, hidden_dim, dropout=0.0,\
                 update='gru', loss=CrossEntropyLoss):
        
        super(NodeROLAND, self).__init__()
        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList()
        for _ in range(num_gnn_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.postprocess1 = Linear(hidden_dim, 3)
        
        #Initialize the loss function to BCEWithLogitsLoss
        self.loss_fn = loss()

        self.update = update
        self.num_gnn_layers = num_gnn_layers
        self.dropout = dropout
        
        self.updates = nn.ModuleList()
        if update=='avg':
            self.tau0 = torch.nn.Parameter(torch.Tensor([0.2]))
        else:
            for _ in range(num_gnn_layers):
                if update=='gru':
                    self.updates.append(GRUCell(hidden_dim, hidden_dim))
                elif update=='mlp':
                    self.updates.append(Linear(hidden_dim*2, hidden_dim))
        self.previous_embeddings = None
        self.device = torch.device('cuda')
        #self.device = 'cpu'
                                    
        
    def reset_loss(self,loss=CrossEntropyLoss):
        self.loss_fn = loss()
        
    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for i in range(self.num_gnn_layers):
            self.convs[i].reset_parameters()
            self.updates[i].reset_parameters()
        self.postprocess1.reset_parameters()

    def set_memory(self, embeddings):
        self.previous_embeddings = [embeddings[i].clone().detach() for i in range(self.num_gnn_layers)]

    def get_memory(self):
        return self.previous_embeddings

    def node_embed(self, x, edge_index, node_index, edge_weight=None):
        current_embeddings = [torch.Tensor([]) for i in range(self.num_gnn_layers)]
        
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #ROLAND forward
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index, edge_weight=edge_weight)
            h = h.relu()
            #Embedding Update after first layer
            if self.update=='gru':
                h = self.updates[z](h.float(), self.previous_embeddings[z].float())
            elif self.update=='mlp':
                hin = torch.cat((h,self.previous_embeddings[z].clone()),dim=1)
                h = self.updates[z](hin)
            else:
                h = torch.Tensor((self.tau0 * self.previous_embeddings[z].clone() + (1-self.tau0) * h.clone()).detach().cpu().numpy()).to(self.device)
            current_embeddings[z] = h.clone()

        self.set_memory(current_embeddings)
        
        return h[node_index]

    def forward(self, x, edge_index, isnap=1, edge_weight=None, previous_embeddings=None, explain=False, *args, **kwargs):
        #You do not need all the parameters to be different to None in test phase
        #You can just use the saved previous embeddings and tau
        if previous_embeddings is not None and isnap > 0: #None if test
            if isinstance(previous_embeddings, list):
                self.previous_embeddings = [previous_embeddings[i].clone() for i in range(self.num_gnn_layers)]
            
        current_embeddings = [torch.Tensor([]) for i in range(self.num_gnn_layers)]
        
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #ROLAND forward
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index, edge_weight=edge_weight)
            h = h.relu()
            #Embedding Update after first layer
            if isnap > 0:
                if self.update=='gru':
                    if explain:
                        h = self.updates[z](h.float(), self.previous_embeddings[z].float())
                    else:
                        #h = h.to(self.device)
                        #self.previous_embeddings[z] = self.previous_embeddings[z].to(self.device)
                        h = torch.Tensor(self.updates[z](h, self.previous_embeddings[z].clone()).detach().cpu().numpy()).to(self.device)
                elif self.update=='mlp':
                    hin = torch.cat((h,self.previous_embeddings[z].clone()),dim=1)
                    if explain:
                        h = self.updates[z](hin)
                    else:
                        h = torch.Tensor(self.updates[z](hin).detach().cpu().numpy()).to(self.device)
                else:
                    h = torch.Tensor((self.tau0 * self.previous_embeddings[z].clone() + (1-self.tau0) * h.clone()).detach().cpu().numpy()).to(self.device)
            current_embeddings[z] = h.clone()

        self.set_memory(current_embeddings)
        
        #return both 
        #i)the predictions for the current snapshot 
        #ii) the embeddings of current snapshot

        h = self.postprocess1(h)
        h = F.log_softmax(h)

        if explain:
            return h #return tuple object may lead to errors for torch_geometric.explain
                
        return h, current_embeddings
    
    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)

class ROLAND(torch.nn.Module):
    def __init__(self, input_dim, num_gnn_layers, hidden_dim, dropout=0.0,\
                 update='gru', loss=BCEWithLogitsLoss):
        
        super(ROLAND, self).__init__()
        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList()
        for _ in range(num_gnn_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.mlp1 = Linear(hidden_dim,hidden_dim)
        self.postprocess1 = Linear(hidden_dim, 2)
        
        #Initialize the loss function to BCEWithLogitsLoss
        self.loss_fn = loss()

        self.update = update
        self.num_gnn_layers = num_gnn_layers
        self.dropout = dropout
        
        self.updates = nn.ModuleList()
        if update=='avg':
            self.tau0 = torch.nn.Parameter(torch.Tensor([0.2]))
        else:
            for _ in range(num_gnn_layers):
                if update=='gru':
                    self.updates.append(GRUCell(hidden_dim, hidden_dim))
                elif update=='mlp':
                    self.updates.append(Linear(hidden_dim*2, hidden_dim))
        self.previous_embeddings = None
        self.device = torch.device('cuda')
        #self.device = 'cpu'
                                    
        
    def reset_loss(self,loss=BCEWithLogitsLoss):
        self.loss_fn = loss()
        
    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for i in range(self.num_gnn_layers):
            self.convs[i].reset_parameters()
            self.updates[i].reset_parameters()
        self.postprocess1.reset_parameters()

    def set_memory(self, embeddings):
        self.previous_embeddings = [embeddings[i].clone().detach() for i in range(self.num_gnn_layers)]

    def get_memory(self):
        return self.previous_embeddings

    def node_embed(self, x, edge_index, node_index):
        current_embeddings = [torch.Tensor([]) for i in range(self.num_gnn_layers)]
        
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #ROLAND forward
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index)
            h = h.relu()
            #Embedding Update after first layer
            if self.update=='gru':
                h = self.updates[z](h.float(), self.previous_embeddings[z].float())
            elif self.update=='mlp':
                hin = torch.cat((h,self.previous_embeddings[z].clone()),dim=1)
                h = self.updates[z](hin)
            else:
                h = torch.Tensor((self.tau0 * self.previous_embeddings[z].clone() + (1-self.tau0) * h.clone()).detach().cpu().numpy()).to(self.device)
            current_embeddings[z] = h.clone()

        self.set_memory(current_embeddings)
        
        return h[node_index]

    def update_memory(self, a, b, c): pass

    def forward(self, x, edge_index, edge_attr, edge_label_index=None, isnap=1, previous_embeddings=None, explain=False, *args, **kwargs):
        #You do not need all the parameters to be different to None in test phase
        #You can just use the saved previous embeddings and tau
        if previous_embeddings is not None and isnap > 0: #None if test
            if isinstance(previous_embeddings, list):
                self.previous_embeddings = [previous_embeddings[i].clone() for i in range(self.num_gnn_layers)]
            
        current_embeddings = [torch.Tensor([]) for i in range(self.num_gnn_layers)]
        
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #ROLAND forward
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index, edge_attr)
            h = h.relu()
            #Embedding Update after first layer
            if isnap > 0:
                if self.update=='gru':
                    if explain:
                        h = self.updates[z](h.float(), self.previous_embeddings[z].float())
                    else:
                        #h = h.to(self.device)
                        #self.previous_embeddings[z] = self.previous_embeddings[z].to(self.device)
                        h = torch.Tensor(self.updates[z](h, self.previous_embeddings[z].clone()).detach().cpu().numpy()).to(self.device)
                elif self.update=='mlp':
                    hin = torch.cat((h,self.previous_embeddings[z].clone()),dim=1)
                    if explain:
                        h = self.updates[z](hin)
                    else:
                        h = torch.Tensor(self.updates[z](hin).detach().cpu().numpy()).to(self.device)
                else:
                    h = torch.Tensor((self.tau0 * self.previous_embeddings[z].clone() + (1-self.tau0) * h.clone()).detach().cpu().numpy()).to(self.device)
            current_embeddings[z] = h.clone()

        self.set_memory(current_embeddings)
            
        #HADAMARD MLP
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst) #hadamard product
        h = self.mlp1(h_hadamard.float())
        h = h.relu()
        h = self.postprocess1(h.float())
        h = torch.sum(h.clone(), dim=-1).clone()
        
        #return both 
        #i)the predictions for the current snapshot 
        #ii) the embeddings of current snapshot

        if explain:
            return h #return tuple object may lead to errors for torch_geometric.explain
                
        return h, current_embeddings, None
    
    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)


class ROLANDMEM(torch.nn.Module):
    def __init__(self,
                 input_dim,
                 num_gnn_layers,
                 hidden_dim,
                 state_dim=64,
                 max_states=12,
                 dropout=0.0,
                 update='gru',
                 loss=BCEWithLogitsLoss):

        super().__init__()

        # --- Node encoder (same as ROLAND) ---
        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim)
            for _ in range(num_gnn_layers)
        ])

        self.updates = nn.ModuleList()
        self.update = update
        self.num_gnn_layers = num_gnn_layers

        if update == 'avg':
            self.tau0 = torch.nn.Parameter(torch.Tensor([0.2]))
        else:
            for _ in range(num_gnn_layers):
                if update == 'gru':
                    self.updates.append(GRUCell(hidden_dim, hidden_dim))
                elif update == 'mlp':
                    self.updates.append(Linear(hidden_dim * 2, hidden_dim))

        self.previous_embeddings = None

        # --- Edge decoder ---
        self.mlp1 = Linear(hidden_dim, hidden_dim)
        self.postprocess1 = Linear(hidden_dim, 1)

        # --- State mechanism ---
        self.state_proj = Linear(hidden_dim, state_dim)
        self.max_states = max_states

        # state_id → { "state": tensor, "edge_score": dict }
        self.state_memory = dict()

        # Learnable fusion weight
        #self.alpha = nn.Parameter(torch.tensor(0.5))
        self.alpha = nn.Parameter(torch.tensor(0.0))  # scalar
        self.tau = 3.0


        self.loss_fn = loss()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _retrieve_state(self, state_emb):
        if len(self.state_memory) == 0:
            return None, None

        sims = []
        for sid, proto in self.state_memory.items():
            sims.append(F.cosine_similarity(state_emb, proto["state"], dim=0))

        sims = torch.stack(sims)
        best = sims.argmax().item()
        sid = list(self.state_memory.keys())[best]

        return sid, sims[best]

    @torch.no_grad()
    def update_memory(self, edge_label_index, link_label, state_id):
        proto = self.state_memory[state_id]
        src, dst = edge_label_index

        for i in range(src.size(0)):
            if link_label[i] == 1:
                u = src[i].item()
                v = dst[i].item()
                proto["edge_score"][(u, v)] += 1.0


    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for i in range(self.num_gnn_layers):
            self.convs[i].reset_parameters()
            self.updates[i].reset_parameters()
        self.postprocess1.reset_parameters()
        self.mlp1.reset_parameters()
        self.state_proj.reset_parameters()

    def forward(self, x, edge_index, edge_attr,
                edge_label_index,
                link_label=None,
                isnap=1,
                previous_embeddings=None, training=True,   *args, **kwargs):

        # --- Load memory ---
        """
        if previous_embeddings is not None and isnap > 0:
            self.previous_embeddings = [
                previous_embeddings[i].detach().clone()
                for i in range(self.num_gnn_layers)
            ]
        """

        # --- Node encoding ---
        h = F.relu(self.preprocess1(x))
        current_embeddings = []

        for z in range(self.num_gnn_layers):
            h_new = F.relu(self.convs[z](h, edge_index, edge_attr))
            """
            if isnap > 0:
                if self.update == 'gru':
                    h = self.updates[z](h_new, self.previous_embeddings[z])
                elif self.update == 'mlp':
                    h = self.updates[z](torch.cat([h_new, self.previous_embeddings[z]], dim=1))
                else:
                    h = self.tau0 * self.previous_embeddings[z] + (1 - self.tau0) * h_new
            else:
                h = h_new

            current_embeddings.append(h.detach().clone())
            """

        self.previous_embeddings = current_embeddings

        # --- Snapshot state embedding ---
        state_emb = F.normalize(self.state_proj(h.mean(dim=0)), dim=0)

        state_id, sim = self._retrieve_state(state_emb)

        # Create new state if needed
        if state_id is None or (sim is not None and sim < 0.8):
            if len(self.state_memory) < self.max_states:
                state_id = len(self.state_memory)
                self.state_memory[state_id] = {
                    "state": state_emb.detach().clone(),
                    "edge_score": defaultdict(float)
                }
        
        src, dst = edge_label_index
        h_src = h[src]
        h_dst = h[dst]
        h_edge = h_src * h_dst

        # GNN score
        z = F.relu(self.mlp1(h_edge))
        gnn_logit = self.postprocess1(z).squeeze(-1)

        # Memory score
        mem_score = torch.zeros_like(gnn_logit)

        # --- Mixed alpha learnable and determ. from novelty
        proto = self.state_memory[state_id]

        alpha = torch.zeros_like(gnn_logit)
        for i in range(src.size(0)):
            u, v = src[i].item(), dst[i].item()
            count = proto["edge_score"].get((u, v), 0.0)
            mem_score[i] = proto["edge_score"].get((u, v), 0.0)
            count_t = torch.tensor(count, device=gnn_logit.device)
            novelty = torch.exp(- count_t / self.tau)
            alpha[i] = (1.0 - novelty) * torch.sigmoid(self.alpha)

        logit = (1 - alpha) * gnn_logit + alpha * mem_score
        """
        for i in range(src.size(0)): 
            u, v = src[i].item(), dst[i].item() 
            mem_score[i] = proto["edge_score"].get((u, v), 0.0)
        # Fusion
        logit = (1 - torch.sigmoid(self.alpha)) * gnn_logit + torch.sigmoid(self.alpha) * mem_score
        """
        return logit, current_embeddings, state_id

    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)


class GNCA(torch.nn.Module):
    def __init__(self, input_dim, num_gnn_layers, hidden_dim, loss=BCEWithLogitsLoss):
        super(GNCA, self).__init__()
        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList()
        for _ in range(num_gnn_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.mlp1 = Linear(hidden_dim,hidden_dim)
        self.postprocess1 = Linear(hidden_dim, 2)
        
        #Initialize the loss function to BCEWithLogitsLoss
        self.loss_fn = loss()

        self.num_gnn_layers = num_gnn_layers

        self.device = torch.device('cuda')
        #self.device = 'cpu'
                                    
        
    def reset_loss(self,loss=BCEWithLogitsLoss):
        self.loss_fn = loss()
        
    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for i in range(self.num_gnn_layers):
            self.convs[i].reset_parameters()
        self.postprocess1.reset_parameters()

    def node_embed(self, x, edge_index, node_index):
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #Message-passing
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index, edge_attr)
            h = h.relu()
        
        return h[node_index]

    def forward(self, x, edge_index, edge_label_index, edge_attr, *args, **kwargs):
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #message-passing
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index, edge_attr)
            h = h.relu()

        #HADAMARD MLP
        h_src = h[edge_label_index[0]]
        h_dst = h[edge_label_index[1]]
        h_hadamard = torch.mul(h_src, h_dst) #hadamard product
        h = self.mlp1(h_hadamard)
        h = h.relu()
        h = self.postprocess1(h)
        h = torch.sum(h.clone(), dim=-1).clone()
                
        return h
    
    def loss(self, pred, link_label):
        return self.loss_fn(pred, link_label)
        