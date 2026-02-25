# run_eval_node.py
import torch
from models_nodeclf import load_trained_model_node
from dataset import load_dataset

from train_models_nodeclf import roland_test_streaming_node

if __name__ == '__main__':
    model_str = 'tgnnmem'
    dataset_str = 'ppi'
    dataset_name_chk = 'Ito'
    dataset_name_unseen = 'Lambert'  # Yu, Lambert

    path_param = f"trained_models/node_{model_str}_{dataset_str}_{dataset_name_chk}.pt"
    model = load_trained_model_node(model_str, path_param, dataset_str, dataset_name_chk)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = load_dataset(dataset_str, dataset_name_unseen)

    mae_list = roland_test_streaming_node(model, dataset, dataset_str, device=device)

    out_path = f'yeast-cycle/{dataset_name_unseen}_yeast-cycle_nodeperf.txt'
    with open(out_path, 'w') as file:
        for perf in mae_list:
            file.write(f'{perf}\n')
    print(f'Saved node-level performance to {out_path}')