import argparse
import torch
import random
import numpy as np
import warnings
from train_models_nodeclf import train_dygformer_future_node_regression, test_expressioncopy, train_tgnn_mem_future_node_regression, train_roland_future_node_regression, train_evolvegcn_future_node_regression, train_gcrngru_future_node_regression, train_gnca_future_node_regression, train_linear_future_node_regression
from models_nodeclf import save_trained_model_node

import json
import os

def save_results(results, model_str, dataset_str, dataset_name, result_type):
    os.makedirs("logs-node", exist_ok=True)

   
    filename = f"logs-node/node_{result_type}_{model_str}_{dataset_str}_{dataset_name}.json"

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)


def main():
    warnings.filterwarnings("ignore")
    
    # Create the argument parser
    parser = argparse.ArgumentParser(description='Process some parameters.')

    # Add --dataset argument with choices
    parser.add_argument('--dataset', type=str, choices=['ppi','grn'], required=True)
    parser.add_argument('--name', type=str, required=True)

    # Add --model argument with choices
    parser.add_argument('--model', type=str, choices=['dygformer','copy','evolvegcn', 'gcrngru', 'linear','roland','gnca', 'tgnnmem'], required=True,
                        help='Choose the model from: [evolvegcn, gcrngru, roland, gnca, tgnnmem]')

    parser.add_argument('--seed', type=int, help='Random seed', default=1234)

    # Parse the arguments
    args = parser.parse_args()

    seed = args.seed
    device = torch.device('cuda')
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.empty_cache()

    model_str = args.model
    dataset_str = args.dataset
    dataset_name = args.name

    # Print out the chosen options
    print(f"Model to train: {args.model}")
    print(f"Dataset: {args.dataset} - {args.name}")

    if model_str == 'evolvegcn':
        model, auprc = train_evolvegcn_future_node_regression(model_str, dataset_str, dataset_name, device=device)
    elif model_str == 'gcrngru':
        model, auprc = train_gcrngru_future_node_regression(model_str, dataset_str, dataset_name, device=device)
    elif model_str == 'roland':
        model, auprc = train_roland_future_node_regression(model_str, dataset_str, dataset_name, device=device)
    elif model_str == 'gnca':
        model, auprc = train_gnca_future_node_regression(model_str, dataset_str, dataset_name, device=device)
    elif model_str == 'tgnnmem':
        model, auprc = train_tgnn_mem_future_node_regression(model_str, dataset_str, dataset_name, device=device)
    elif model_str == 'linear':
        model, auprc = train_linear_future_node_regression(model_str, dataset_str, dataset_name, device=device)
    elif model_str == 'copy':
        auprc = test_expressioncopy(dataset_str, dataset_name, device=device)
    elif model_str == 'dygformer':
        model, auprc = train_dygformer_future_node_regression(model_str, dataset_str, dataset_name, device=device)

    print(f"Saving results in logs-node/node_regr_{model_str}_{dataset_str}_{dataset_name}.txt")

    if model_str != "copy":
        print(f"Saving {model} as trained_models/node_{model_str}_{dataset_str}_{dataset_name}.pt")
        save_trained_model_node(model, model_str, dataset_str, dataset_name)
    save_results(auprc, model_str, dataset_str, dataset_name, "regr")
    
    print('Done')
    
if __name__ == '__main__':
    main()