import argparse
import torch
import random
import numpy as np
from torch.utils.data import Dataset
import datetime


def init_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_local_time():
    # 这个函数返回当前本地时间，并将其格式化为 月-日-年_时-分-秒 的形式
    return datetime.datetime.now().strftime('%b-%d-%Y_%H-%M-%S')


def parse_args():
    parser = argparse.ArgumentParser(description="DVCFREL")
    parser.add_argument('--dataset', type=str, default="beauty")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_batch_size', default=2048, type=int)
    parser.add_argument('--test_batch_size', default=2048, type=int)
    parser.add_argument('--lr', default=0.0001, type=float)
    parser.add_argument('--maxlen', default=20, type=int)
    parser.add_argument('--hidden_size', default=256, type=int)
    parser.add_argument('--n_layers', default=2, type=int)
    parser.add_argument('--num_epochs', default=200, type=int)
    parser.add_argument('--n_heads', default=4, type=int)
    parser.add_argument('--hidden_dropout_prob', default=0.5, type=float)
    parser.add_argument('--attn_dropout_prob', default=0.5, type=float)
    parser.add_argument('--layer_norm_eps', default=1e-12, type=float)
    parser.add_argument('--l2_decay', type=float, default=1e-6)
    parser.add_argument('--text_dim', default=4096, type=int)
    parser.add_argument('--switch_epoch', default=51, type=int)
    parser.add_argument('--semantic_id_nums', default=1024, type=int)
    parser.add_argument('--embedding_model', default="SFR-Embedding-Mistral", type=str)
    parser.add_argument('--data_root_dir', default="", type=str)
    parser.add_argument('--log_root_dir', default="", type=str)
    parser.add_argument('--checkpoints_path', default="", type=str)
    parser.add_argument('--file_suffix', default=".index.json", type=str)
    parser.add_argument('--model_name', default="DVCFREL", type=str)
    parser.add_argument('--fusion_type', default="none", type=str)
    parser.add_argument('--cross_lambda', default=1, type=float)
    parser.add_argument('--rec_lambda', default=0.6, type=float)
    parser.add_argument('--metric_index', default=2, type=int)
    parser.add_argument('--p', default=4, type=int)
    parser.add_argument('--device', default="cuda", type=str)
    parser.add_argument('--experiment', default="", type=str)
    return parser


class SeqDataset(Dataset):
    def __init__(self, data):
        self.uid_data = [torch.tensor(uid, dtype=torch.long) for uid in data['uid']]
        self.seq_data = [torch.tensor(seq, dtype=torch.long) for seq in data['seq']]
        self.len_seq_data = [torch.tensor(len_seq, dtype=torch.long) for len_seq in data['len_seq']]
        self.next_data = [torch.tensor(next_val, dtype=torch.long) for next_val in data['next']]

    def __len__(self):
        return len(self.seq_data)

    def __getitem__(self, idx):
        return {'uid': self.uid_data[idx], 'seq': self.seq_data[idx], 'len_seq': self.len_seq_data[idx],
                'next': self.next_data[idx] - 1}


def evaluate(model, loader, device):
    total_purchase = 0.0
    hit_purchase = [0, 0, 0, 0, 0]
    ndcg_purchase = [0, 0, 0, 0, 0]
    mrr_purchase = [0, 0, 0, 0, 0]
    topk = [1, 5, 10, 20, 50]

    for batch in loader:
        uids = batch['uid'].to(device)
        seq = batch["seq"].to(device)
        target = batch["next"]

        prediction = model.predict(uids, seq)
        _, topK = prediction.topk(100, dim=1, largest=True, sorted=True)
        topK = topK.cpu().detach().numpy()
        sorted_list2 = np.flip(topK, axis=1)
        calculate_hit_loader(sorted_list2, topk, target, hit_purchase, ndcg_purchase, mrr_purchase)
        total_purchase += len(seq)

    hr_list = []
    ndcg_list = []
    mrr_list = []
    for i in range(len(topk)):
        hr_purchase = hit_purchase[i] / total_purchase
        ng_purchase = ndcg_purchase[i] / total_purchase
        mr_purchase = mrr_purchase[i] / total_purchase
        hr_list.append(hr_purchase)
        ndcg_list.append(ng_purchase)
        mrr_list.append(mr_purchase)
    print_log(hr_list, ndcg_list, mrr_list)

    return hr_list, ndcg_list, mrr_list


def calculate_hit_loader(sorted_list, topk, true_items, hit_purchase, ndcg_purchase, mrr_purchase):
    true_items = true_items.tolist()
    for i in range(len(topk)):
        rec_list = sorted_list[:, -topk[i]:]

        for j in range(len(true_items)):
            if true_items[j] in rec_list[j]:
                rank = topk[i] - np.argwhere(rec_list[j] == true_items[j])[0, 0]
                hit_purchase[i] += 1.0
                ndcg_purchase[i] += 1.0 / np.log2(rank + 1)
                mrr_purchase[i] += 1.0 / rank


def write_log(f, stage, hr_list, ndcg_list, mrr_list):
    topk = [1, 5, 10, 20, 50]
    f.write(f"{stage} Results:\n")
    f.write('{:<10s} {:<10s} {:<10s}\n'.format("ACC", "ACC", "ACC"))
    f.write('{:<10.6f} {:<10.6f} {:<10.6f}\n'.format(hr_list[0], ndcg_list[0], mrr_list[0]))

    f.write('{:<10s} {:<10s} {:<10s} {:<10s}\n'.format(
        'HR@' + str(topk[1]), 'HR@' + str(topk[2]), 'HR@' + str(topk[3]), 'HR@' + str(topk[4])
    ))
    f.write('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}\n'.format(
        hr_list[1], hr_list[2], hr_list[3], hr_list[4]
    ))

    f.write('{:<10s} {:<10s} {:<10s} {:<10s}\n'.format(
        'NDCG@' + str(topk[1]), 'NDCG@' + str(topk[2]), 'NDCG@' + str(topk[3]), 'NDCG@' + str(topk[4])
    ))
    f.write('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}\n'.format(
        ndcg_list[1], ndcg_list[2], ndcg_list[3], ndcg_list[4]
    ))

    f.write('{:<10s} {:<10s} {:<10s} {:<10s}\n'.format(
        'MRR@' + str(topk[1]), 'MRR@' + str(topk[2]), 'MRR@' + str(topk[3]), 'MRR@' + str(topk[4])
    ))
    f.write('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}\n'.format(
        mrr_list[1], mrr_list[2], mrr_list[3], mrr_list[4]
    ))
    f.write('\n')


def print_log(hr_list, ndcg_list, mrr_list):
    topk = [1, 5, 10, 20, 50]
    print('{:<10s} {:<10s} {:<10s}'.format("ACC", "ACC", "ACC"))
    print('{:<10.6f} {:<10.6f} {:<10.6f}'.format(hr_list[0], ndcg_list[0], mrr_list[0]))

    print('{:<10s} {:<10s} {:<10s} {:<10s}'.format(
        'HR@' + str(topk[1]), 'HR@' + str(topk[2]), 'HR@' + str(topk[3]), 'HR@' + str(topk[4])
    ))
    print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(
        hr_list[1], hr_list[2], hr_list[3], hr_list[4]
    ))

    print('{:<10s} {:<10s} {:<10s} {:<10s}'.format(
        'NDCG@' + str(topk[1]), 'NDCG@' + str(topk[2]), 'NDCG@' + str(topk[3]), 'NDCG@' + str(topk[4])
    ))
    print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(
        ndcg_list[1], ndcg_list[2], ndcg_list[3], ndcg_list[4]
    ))

    print('{:<10s} {:<10s} {:<10s} {:<10s}'.format(
        'MRR@' + str(topk[1]), 'MRR@' + str(topk[2]), 'MRR@' + str(topk[3]), 'MRR@' + str(topk[4])
    ))
    print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(
        mrr_list[1], mrr_list[2], mrr_list[3], mrr_list[4]
    ))
    print()


class EvaluationStrategy:
    def __init__(self, switch_epoch=50):
        self.switch_epoch = switch_epoch

    def is_better(self, epoch, current_metrics, best_metrics):
        curr_hr, curr_ndcg = current_metrics['hr'], current_metrics['ndcg']
        best_hr, best_ndcg = best_metrics['hr'], best_metrics['ndcg']
        if epoch <= self.switch_epoch:
            return curr_ndcg > best_ndcg or curr_hr > best_hr
        else:
            return curr_ndcg > best_ndcg and curr_hr > best_hr
