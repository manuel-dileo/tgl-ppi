import argparse
import torch
import random
import numpy as np
import warnings
from train_models import train_gcrngru, train_evolvegcn, train_dygformer, train_roland, train_gnca, test_edgebank, test_edgecopy, train_roland_mem
from models import save_trained_model

import json
import os

def save_results(results, model_str, dataset_str, dataset_name, result_type, ns, new_edges):
    os.makedirs("logs", exist_ok=True)

    if new_edges:
        filename = f"logs/ne_{result_type}_{ns}_{model_str}_{dataset_str}_{dataset_name}.json"
    else:
        filename = f"logs/{result_type}_{ns}_{model_str}_{dataset_str}_{dataset_name}.json"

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
    parser.add_argument('--model', type=str, choices=['dygformer','evolvegcn', 'gcrngru', 'roland','gnca', 'edgebank', 'tgnnmem', 'edgecopy'], required=True,
                        help='Choose the model from: [evolvegcn, gcrngru, roland, gnca, edgebank, rolandmem]')

    parser.add_argument('--ns', type=str, choices=['random','historical','active'])

    parser.add_argument('--seed', type=int, help='Random seed', default=1234)

    parser.add_argument(
        '--new_edges',
        action='store_true',
        help='If set, evaluate only on new edges never seen in previous snapshots'
    )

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
    ns = args.ns
    new_edges_only = args.new_edges

    # Print out the chosen options
    print(f"Model to train: {args.model}")
    print(f"Dataset: {args.dataset} - {args.name}")

    if model_str == 'evolvegcn':
        model, auprc = train_evolvegcn(model_str, dataset_str, dataset_name, ns, new_edges_only, device=device)
    elif model_str == 'gcrngru':
        model, auprc = train_gcrngru(model_str, dataset_str, dataset_name, ns, new_edges_only, device=device)
    elif model_str == 'roland':
        model, auprc = train_roland(model_str, dataset_str, dataset_name, ns, new_edges_only, device=device)
    elif model_str == 'gnca':
        model, auprc = train_gnca(model_str, dataset_str, dataset_name, ns, new_edges_only, device=device)
    elif model_str == 'edgebank':
        auprc = test_edgebank(dataset_str, dataset_name, ns, new_edges_only)
    elif model_str == 'edgecopy':
        auprc = test_edgecopy(dataset_str, dataset_name, ns, new_edges_only)
    elif model_str == 'tgnnmem':
        model, auprc = train_roland_mem(model_str, dataset_str, dataset_name, ns, new_edges_only, device=device)
    elif model_str == 'dygformer':
        model, auprc = train_dygformer(model_str, dataset_str, dataset_name, ns, new_edges_only, device=device)


    print(f"Saving results in logs/(ne)_live_{ns}_{model_str}_{dataset_str}_{dataset_name}.txt")

    if model_str != 'edgebank' and model_str != "edgecopy":
        print(f"Saving {model} as trained_models/(ne)_{model_str}_{dataset_str}_{dataset_name}_{ns}.pt")
        save_trained_model(model, model_str, dataset_str, dataset_name, ns, new_edges_only)
    save_results(auprc, model_str, dataset_str, dataset_name, "live", ns, new_edges_only)
    
    print('Done')
    
if __name__ == '__main__':
    main()
