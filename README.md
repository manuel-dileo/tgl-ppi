# Learning from dynamic PPIs with temporal GNNs
This repository contains the code behind the paper "Learning from dynamic protein interaction networks with state-memory temporal graph neural networks" under review.

## Download the datasets

To download the datasets just clone the original [DPPIN repository](https://github.com/DongqiFu/DPPIN) in the working directory of this repo.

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

We developed SM-TGNN using [Pytorch Geometric (PyG)](https://pyg.org/). For EvolveGCN and GCRN-GRU, we use the implementation available in [Pytorch Geometric Temporal](https://pytorch-geometric-temporal.readthedocs.io/en/latest/). We ran our experiments on NVIDIA H200 and max 8GB RAM. The overall experiments discussed in the paper takes globally no more than 24 hours of training in our system. We report the configuration of hyperparameters for SM-TGNN in the following table:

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
