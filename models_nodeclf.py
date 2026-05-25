import torch
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss, GRUCell, CrossEntropyLoss
from torch_geometric.data import Data

import torch_geometric.transforms as T
from torch_geometric.nn import GCNConv,SAGEConv,GATv2Conv, GINConv, Linear, GraphConv, ChebConv

import torch
import numpy as np

from torch_geometric_temporal.nn.recurrent import GConvGRU,  EvolveGCNH, EvolveGCNO
import torch.nn as nn

from collections import defaultdict

dataset_dim = {
    'ppi':{
        'input_dim': 1,
        'hidden_dim': 128,
        'output_dim': 1,
    },
    'grn':{
        'input_dim': 1,
        'hidden_dim': 32,
        'output_dim': 1 
    }
}

def load_model_node(model_str, dataset):
    emb = None
    if model_str == 'evolvegcn':
        model = NodeEvolveGCN(input_dim = dataset_dim[dataset]['input_dim'], hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'gcrngru':
        model = NodeGCRNGRU(input_dim = dataset_dim[dataset]['input_dim'], hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'gnca':
        model = NodeGNCA(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'roland':
        model = NodeROLAND(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'tgnnmem':
        model = NodeTGNNMem(input_dim = dataset_dim[dataset]['input_dim'], num_gnn_layers=2, hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'linear':
        model = LinearModel(input_dim = dataset_dim[dataset]['input_dim'], hidden_dim=dataset_dim[dataset]['hidden_dim'], output_dim=dataset_dim[dataset]['output_dim'])
    elif model_str == 'dygformer':
        model = NodeDygformer(
            input_dim=dataset_dim[dataset]['input_dim'],
            hidden_dim=dataset_dim[dataset]['hidden_dim'],
            output_dim=dataset_dim[dataset]['output_dim']
        )
    return model

def save_trained_model_node(model, model_str, dataset_str, dataset_name):
    base = 'trained_models/node_'
    if model_str == 'roland': 
        torch.save(model.get_memory(), f'{base}{model_str}_{dataset_str}_{dataset_name}_mem.pt')
    torch.save(model.state_dict(), f'{base}{model_str}_{dataset_str}_{dataset_name}.pt')

def load_trained_model_node(model_str, path_param, dataset_str, dataset_name):
    model = load_model_node(model_str, dataset_str)
    model.load_state_dict(torch.load(path_param, weights_only=False))
    memory = None
    if 'roland' == model_str:
        memory = torch.load(f'trained_models/node_{model_str}_{dataset_str}_{dataset_name}_mem.pt')
        model.set_memory(memory)
    return model

class NodeEvolveGCN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=1):
        super(NodeEvolveGCN, self).__init__()
        self.pre = torch.nn.Linear(input_dim,hidden_dim)
        self.evolve = EvolveGCNO(hidden_dim)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)
        self.memory = None
        
    def reset_parameters(self):
        self.post.reset_parameters()

    def forward(self, x, edge_index, edge_attr, *args, **kwargs):
        h = self.pre(x.float())
        h = self.evolve(h, edge_index, edge_attr)
        h = F.relu(h)
        h = self.mlp1(h).relu()
        h = self.post(h)
        return h

class NodeGCRNGRU(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=1, loss_fn=BCEWithLogitsLoss):
        super(NodeGCRNGRU, self).__init__()
        self.pre = torch.nn.Linear(input_dim,hidden_dim)
        self.evolve = GConvGRU(hidden_dim, hidden_dim, 2)
        self.mlp1 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.post = torch.nn.Linear(hidden_dim, output_dim)
        
    def reset_parameters(self):
        self.pre.reset_parameters()
        self.mlp1.reset_parameters()
        self.post.reset_parameters()

    def forward(self, x, edge_index, edge_attr, *args, **kwargs):
        h = self.pre(x.float())
        h = self.evolve(h.float(), edge_index.long(), edge_attr)
        h = F.relu(h)
        h = self.mlp1(h).relu()
        h = self.post(h)

        return h.float()


class NodeGNCA(torch.nn.Module):
    def __init__(self, input_dim, num_gnn_layers, hidden_dim, output_dim=1):
        super(NodeGNCA, self).__init__()
        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList()
        for _ in range(num_gnn_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.mlp1 = Linear(hidden_dim,hidden_dim)
        self.postprocess1 = Linear(hidden_dim, output_dim)

        self.num_gnn_layers = num_gnn_layers

        self.device = torch.device('cuda')
        #self.device = 'cpu'
        
    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for i in range(self.num_gnn_layers):
            self.convs[i].reset_parameters()
        self.postprocess1.reset_parameters()

    def forward(self, x, edge_index, edge_attr, *args, **kwargs):
        #Preprocess node repr
        h = self.preprocess1(x)
        h = h.relu()
        
        #message-passing
        for z in range(self.num_gnn_layers):
            h = self.convs[z](h, edge_index, edge_attr)
            h = h.relu()

        h = self.mlp1(h).relu()
        h = self.postprocess1(h)

        return h

class LinearModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=1):
        super(LinearModel, self).__init__()
        self.preprocess1 = Linear(input_dim, output_dim)
        self.postprocess1 = Linear(hidden_dim, output_dim)

        self.device = torch.device('cuda')
        #self.device = 'cpu'
        
    def reset_parameters(self):
        self.preprocess1.reset_parameters()

    def forward(self, x, edge_index, edge_attr, *args, **kwargs):
        #Preprocess node repr
        h = self.preprocess1(x)

        return h

class NodeROLAND(torch.nn.Module):
    def __init__(self, input_dim, num_gnn_layers, hidden_dim, output_dim=1, dropout=0.0,\
                 update='gru'):
        
        super(NodeROLAND, self).__init__()
        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList()
        for _ in range(num_gnn_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.mlp1 = Linear(hidden_dim, hidden_dim)
        self.postprocess1 = Linear(hidden_dim, output_dim)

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
        
    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for i in range(self.num_gnn_layers):
            self.convs[i].reset_parameters()
            self.updates[i].reset_parameters()
        self.mlp1.reset_parameters()
        self.postprocess1.reset_parameters()

    def set_memory(self, embeddings):
        self.previous_embeddings = [embeddings[i].clone().detach() for i in range(self.num_gnn_layers)]

    def get_memory(self):
        return self.previous_embeddings

    def forward(self, x, edge_index, edge_attr, isnap=1, previous_embeddings=None, *args, **kwargs):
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

        h = self.mlp1(h).relu()
        h = self.postprocess1(h)
        #h = F.log_softmax(h)
                
        return h, current_embeddings, None
    
    def node_embed(self, x, edge_index, edge_attr, isnap=1, previous_embeddings=None, *args, **kwargs):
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

        h = self.mlp1(h)
                
        return h

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, GRUCell
from torch_geometric.nn import GCNConv
from collections import defaultdict

class NodeTGNNMem(nn.Module):
    def __init__(self,
                 input_dim,
                 num_gnn_layers,
                 hidden_dim,
                 output_dim=1,
                 state_dim=64,
                 max_states=12,
                 dropout=0.0):

        super(NodeTGNNMem, self).__init__()

        # -------------------------------
        # Node encoder (GNN)
        # -------------------------------
        self.preprocess1 = nn.Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList([ChebConv(hidden_dim, hidden_dim, K=1)
                                    for _ in range(num_gnn_layers)])
        self.num_gnn_layers = num_gnn_layers
        
        # -------------------------------
        # Node regression head
        # -------------------------------
        self.mlp1 = nn.Linear(hidden_dim, hidden_dim)
        self.out_reg = nn.Linear(hidden_dim, output_dim)

        # -------------------------------
        # State memory
        # -------------------------------
        self.state_proj = nn.Linear(hidden_dim, state_dim)
        self.max_states = max_states
        self.state_memory = dict()  # state_id → {"state": tensor, "node_last": dict}
        
        # -------------------------------
        # Fusion weight (residual gating)
        # -------------------------------
        self.alpha = nn.Parameter(torch.tensor(-3.0))  # start giving priority to GNN

    # -------------------------------
    # Retrieve most similar state
    # -------------------------------
    def _retrieve_state(self, state_emb):
        if len(self.state_memory) == 0:
            return None, None

        sims = []
        for sid, proto in self.state_memory.items():
            sims.append(F.cosine_similarity(state_emb, proto["state"], dim=0))
        sims = torch.stack(sims)
        best_idx = sims.argmax().item()
        sid = list(self.state_memory.keys())[best_idx]
        return sid, sims[best_idx]

    # -------------------------------
    # Update memory (after backward)
    # -------------------------------
    @torch.no_grad()
    def update_memory(self, node_ids, targets, state_id):
        proto = self.state_memory[state_id]
        for i in range(node_ids.size(0)):
            nid = node_ids[i].item()
            val = targets[i].item()
            proto["node_last"][nid] = val  # save last target

    # -------------------------------
    # Reset
    # -------------------------------
    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        self.mlp1.reset_parameters()
        self.out_reg.reset_parameters()
        self.state_proj.reset_parameters()

    # -------------------------------
    # Forward
    # -------------------------------
    def forward(self, x, edge_index, edge_attr=None, isnap=1, previous_embeddings=None, *args, **kwargs):
        # -------- Node encoding (GNN) --------
        h = F.relu(self.preprocess1(x))
        for z in range(self.num_gnn_layers):
            h = F.relu(self.convs[z](h, edge_index))

        # -------- Snapshot state embedding --------
        state_emb = F.normalize(self.state_proj(h.mean(dim=0)), dim=0)
        state_id, sim = self._retrieve_state(state_emb)

        # -------- Create new state if needed --------
        if state_id is None or (sim is not None and sim < 0.8):
            if len(self.state_memory) < self.max_states:
                state_id = len(self.state_memory)
                self.state_memory[state_id] = {
                    "state": state_emb.detach().clone(),
                    "node_last": dict()
                }

        proto = self.state_memory[state_id]

        # -------- GNN node regression --------
        z = F.relu(self.mlp1(h))
        gnn_pred = self.out_reg(z).squeeze(-1)

        # -------- Memory prediction --------
        mem_pred = torch.zeros_like(gnn_pred)
        for i in range(h.size(0)):
            mem_pred[i] = proto["node_last"].get(i, 0.0)

        # Optional: normalize memory pred if needed
        mem_pred = torch.tanh(mem_pred)

        # -------- Residual fusion --------
        if sim is None:
            reliability = torch.zeros_like(gnn_pred)
        else:
            reliability = torch.full_like(gnn_pred, float(sim)).clamp(0.0, 1.0)

        beta = torch.sigmoid(self.alpha) * reliability
        #final_pred = gnn_pred + beta * mem_pred
        #final_pred = beta * mem_pred
        final_pred = gnn_pred + 0.5 * mem_pred
        
        return final_pred, [], state_id

    def node_embed(self, x, edge_index, edge_attr=None, isnap=1, previous_embeddings=None, *args, **kwargs):
        # -------- Node encoding (GNN) --------
        h = F.relu(self.preprocess1(x))
        for z in range(self.num_gnn_layers):
            h = F.relu(self.convs[z](h, edge_index))

        # -------- GNN node regression --------
        z = self.mlp1(h)

        return z

class NodeDygformer(torch.nn.Module):
    """
    Snapshot-compatible DyGFormer-style model for node regression.

    It mirrors Dygformer, but predicts one value per node instead of one
    logit per candidate edge.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        output_dim=1,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
    ):
        super(NodeDygformer, self).__init__()

        self.preprocess1 = Linear(input_dim, hidden_dim)
        self.struct_conv = GCNConv(hidden_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.node_role = nn.Parameter(torch.randn(1, 1, hidden_dim))

        self.mlp1 = Linear(hidden_dim, hidden_dim)
        self.postprocess1 = Linear(hidden_dim, output_dim)

        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

    def reset_parameters(self):
        self.preprocess1.reset_parameters()
        self.struct_conv.reset_parameters()
        self.mlp1.reset_parameters()
        self.postprocess1.reset_parameters()

        nn.init.normal_(self.node_role, std=0.02)

        for module in self.transformer.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

    def _edge_weight(self, edge_attr):
        if edge_attr is None:
            return None

        if edge_attr.dim() > 1 and edge_attr.size(-1) == 1:
            return edge_attr.view(-1).float()

        if edge_attr.dim() == 1:
            return edge_attr.float()

        return None

    def _encode_nodes(self, x, edge_index, edge_attr=None):
        h = self.preprocess1(x.float())
        h = F.relu(h)

        edge_weight = self._edge_weight(edge_attr)
        h = self.struct_conv(h, edge_index.long(), edge_weight)
        h = F.relu(h)

        # One-token sequence per node.
        tokens = h.unsqueeze(1) + self.node_role
        z = self.transformer(tokens).squeeze(1)

        return z

    def forward(
        self,
        x,
        edge_index,
        edge_attr=None,
        isnap=1,
        previous_embeddings=None,
        *args,
        **kwargs
    ):
        h = self._encode_nodes(x, edge_index, edge_attr)

        h = self.mlp1(h)
        h = F.relu(h)
        h = self.postprocess1(h)

        return h

    def node_embed(
        self,
        x,
        edge_index,
        edge_attr=None,
        isnap=1,
        previous_embeddings=None,
        *args,
        **kwargs
    ):
        h = self._encode_nodes(x, edge_index, edge_attr)
        h = self.mlp1(h)
        return h