import os
from time import ctime

import torch
from torch.backends import cudnn
from torch.utils import data as Data

from utils import metrics, metrics_per_sample, set_seed

cudnn.benchmark = True
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def test(test_data, test_target_data, test_neigh_data,
         batch_size,dataset_name, topn, model_type, model_name, model, k, seed=4719, extra=None):
    print(f'{dataset_name} testing ...', ctime())
    test_dataset = Data.TensorDataset(test_data, test_target_data, test_neigh_data)
    test_loader = Data.DataLoader(test_dataset, batch_size, shuffle=False, num_workers=4)
    print(f'dataset: {dataset_name} model_type: {model_type}, topN: {topn}, k: {k}')

    model.to(device)
    model.load_state_dict(torch.load('./save_model/' + model_name + '.pth'))
    model.eval()
    # multi_dynamic_routing draws torch.randn at every forward pass, including evaluation:
    # reseed so the test score of a checkpoint does not depend on how much RNG training consumed
    set_seed(seed)
    hits, ndcgs = metrics_per_sample(model, test_loader, topn)
    test_hr, test_ndcg = float(hits.mean()), float(ndcgs.mean())
    print('test_HR:', test_hr)
    print('test_NDCG:', test_ndcg)

    # L3: split the test users by whether their target appears in their (visible) neighbour items
    in_neigh = (test_neigh_data == test_target_data[:, None, None]).flatten(1).any(dim=1).numpy()
    row = dict(extra or {})
    row.update({'test_hr': test_hr, 'test_ndcg': test_ndcg,
                'frac_tgt_in_neigh': float(in_neigh.mean()),
                'hr_tgt_in_neigh': float(hits[in_neigh].mean()) if in_neigh.any() else float('nan'),
                'hr_tgt_not_in_neigh': float(hits[~in_neigh].mean()) if (~in_neigh).any() else float('nan')})
    write_header = not os.path.exists('results.csv')
    with open('results.csv', 'a') as f:
        if write_header:
            f.write(','.join(row.keys()) + '\n')
        f.write(','.join(str(v) for v in row.values()) + '\n')

    with open('note.txt', 'a') as f:
        f.write(model_name + ':')
        s2 = 'test: ' + 'HR: ' + str(test_hr) + ' NDCG: ' + str(test_ndcg)
        f.write(s2 + '\n')
