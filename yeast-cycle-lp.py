import torch
from train_models import ev_test_streaming, roland_test_streaming
from models import load_trained_model
from dataset import load_dataset

if __name__=='__main__':
    model_str = 'roland'
    dataset_str = 'ppi'
    dataset_name_chk = 'Ito'
    ns = 'active'
    dataset_name_unseen = 'Lambert' #Yu, Lambert


    path_param = f"trained_models/{model_str}_{dataset_str}_{dataset_name_chk}_{ns}.pt"
    model = load_trained_model(model_str, path_param, dataset_str, dataset_name_chk, ns, False)

    device = torch.device('cuda')
    dataset = load_dataset(dataset_str, dataset_name_unseen)
    auprc = roland_test_streaming(model, dataset, dataset_str, device=device)

    with open(f'yeast-cycle/{dataset_name_unseen}_yeast-cycle_perf.txt','w') as file:
        for perf in auprc:
            file.write(f'{perf}\n')