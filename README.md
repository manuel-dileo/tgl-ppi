# Learning from dynamic PPIs with temporal GNNs
This repository contains the code behind the paper "Learning from dynamic protein interaction networks with state-memory temporal graph neural networks", accepted at Machine Learning Journal.

## Cite

If you use the code of this repository for your project or you find the work interesting, please cite the following work: 

Dileo, M., Sottoriva, A. Learning from Dynamic Protein Interaction Networks with State-Memory Temporal Graph Neural Networks. Mach Learn 115, 184 (2026). https://doi.org/10.1007/s10994-026-07122-x

```bibtex
﻿﻿@Article{Dileo2026PPI,
author={Dileo, Manuel
and Sottoriva, Andrea},
title={Learning from Dynamic Protein Interaction Networks with State-Memory Temporal Graph Neural Networks},
journal={Machine Learning},
year={2026},
month={Jul},
day={21},
volume={115},
number={8},
pages={184},
abstract={Modeling the temporal evolution of biological systems is fundamental for understanding cellular dynamics and anticipating future functional states. While temporal graph neural networks (TGNNs) have achieved remarkable success in social and financial domains, their evaluation on dynamic biological systems remains largely unexplored. In this work, we provide the first systematic benchmark of discrete-time temporal graph neural networks on dynamic protein-protein interaction (PPI) networks, considering both future link prediction and future gene expression forecasting as complementary structure- and node-level tasks. To capture the recurring and synchronized nature of biological dynamics, we introduce State-Memory Temporal Graph Neural Networks (SM-TGNN), a novel architecture that augments message passing with a compact state-memory mechanism designed to model recurrent structural regimes without relying on sequential recurrent units. Across multiple yeast PPI datasets, SM-TGNN achieves consistently competitive performance in predicting future protein interactions and gene expression profiles, matching or exceeding existing neural approaches across most evaluation settings. At the same time, the strong results obtained by memory-based baselines indicate that temporal link prediction in dynamic biological networks remains a particularly challenging task, requiring models capable of capturing recurrent interaction regimes and long-term temporal dependencies. Notably, a model pre-trained on one PPI network achieves competitive performance when transferred to a distinct yeast cell-cycle dataset, suggesting that the learned state representations capture recurring temporal structures that can partially generalize across related biological settings. Furthermore, SM-TGNN offers competitive inference-time and memory efficiency compared to standard TGNN architectures. Our results demonstrate that state-based temporal modeling provides an effective and scalable inductive bias for learning from dynamic biological networks, opening new directions for temporal graph learning as an AI-driven simulation of cellular processes.},
issn={1573-0565},
doi={10.1007/s10994-026-07122-x},
url={https://doi.org/10.1007/s10994-026-07122-x}
}
```

## Get the datasets

Constructed temporal networked data are available in our repo under the DPPIN Folder. They shared the same data source from the original DPPIN repo, but the methodology construction is different (see the respective papers).

## Reproduce the results

In order to reproduce the results, first install the requirements with:
```
pip install -r requirements.txt
```

### Reproduce link prediction results
In order to reproduce the link prediction results, here it is a template script for running the experiments:

```
name="Ito"
model="roland"

python train_lp.py --model $model --dataset ppi --name $name --ns active
```

### Reproduce gene expression prediction results
In order to reproduce the future gene expression results, here it is a template script for running the experiments:

```
name="Ito"
model="tgnnmem"

python train_nodeclf.py --model $model --dataset ppi --name $name
```

### Simulate unseen yeast cell cycle
In order to reproduce the simulation of an unseen yeast cell cycle, run:

```
python yeast-cycle-lp.py
python yeast-cycle-gene.py
```

## Additional details

We developed SM-TGNN using [Pytorch Geometric (PyG)](https://pyg.org/). For EvolveGCN and GCRN-GRU, we use the implementation available in [Pytorch Geometric Temporal](https://pytorch-geometric-temporal.readthedocs.io/en/latest/). We ran our experiments on NVIDIA H200 and max 8GB RAM. The overall experiments discussed in the paper takes globally no more than 24 hours of training in our system. All the models were trained using the same embedding dimension for fairness. We adopted standard values for learning rate and weight decay. We report the configuration of hyperparameters for SM-TGNN in the following table:

| Hyperparameter | Value |
|----------------|-------|
| Optimizer      | Adam  |
| Learning rate  | 0.01  |
| Weight Decay   | 5e-3  |
| Epochs         | 1000  |
| Embedding_dim  | 128   |
| Initial alpha  | -2.0  |
| Tau            | 3.0   |
| Memory slots K | 12    |
