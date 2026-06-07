from copy import deepcopy

from dvcfrel import DVCFREL
from utils import parse_args, init_seed, get_local_time, SeqDataset, evaluate, write_log, print_log, EvaluationStrategy
import os
import torch
import pandas as pd
from torch.utils.data import DataLoader

from tqdm import tqdm

if __name__ == '__main__':
    parser = parse_args()
    args = parser.parse_args()
    init_seed(args.seed)

    local_time = get_local_time()
    log_dir_path = os.path.join(args.log_root_dir, args.dataset, args.model_name, local_time)
    print("日志目录：" + log_dir_path)
    if not os.path.isdir(log_dir_path):
        os.makedirs(log_dir_path)
    with open(os.path.join(log_dir_path, 'args.txt'), 'w') as f:
        if args.experiment != "":
            f.write("current experiment: " + args.experiment + "\n\n")
        f.write('\n'.join([str(k) + ',' + str(v) for k, v in sorted(vars(args).items(), key=lambda x: x[0])]))

    data_statis = pd.read_pickle(os.path.join(args.data_root_dir, args.dataset, 'data_statis.df'))
    item_num = data_statis["item_num"][0]
    user_num = data_statis["user_num"][0]

    train_data = pd.read_pickle(os.path.join(args.data_root_dir, args.dataset, 'train_data.df'))
    train_data.reset_index(inplace=True, drop=True)
    train_dataset = SeqDataset(train_data)
    train_loader = DataLoader(train_dataset, batch_size=args.train_batch_size, shuffle=True)

    val_data = pd.read_pickle(os.path.join(args.data_root_dir, args.dataset, 'val_data.df'))
    val_data.reset_index(inplace=True, drop=True)
    val_dataset = SeqDataset(val_data)
    val_loader = DataLoader(val_dataset, batch_size=args.test_batch_size)

    test_data = pd.read_pickle(os.path.join(args.data_root_dir, args.dataset, 'test_data.df'))
    test_data.reset_index(inplace=True, drop=True)
    test_dataset = SeqDataset(test_data)
    test_loader = DataLoader(test_dataset, batch_size=args.test_batch_size)

    model = DVCFREL(user_num, item_num, args).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2_decay, betas=(0.9, 0.98))
    strategy = EvaluationStrategy(args.switch_epoch)

    f = open(os.path.join(log_dir_path, 'logs.txt'), 'w')

    epoch_start_idx = 1
    best_val_metrics = {'hr': 0, 'ndcg': 0}
    current_val_metrics = {'hr': 0, 'ndcg': 0}
    best_epoch = 0
    best_state_dict = None
    patience = 20
    counter = 0
    metric_index = args.metric_index
    map_k = {
        0: 1,
        1: 5,
        2: 10,
        3: 20,
        4: 50
    }

    # ==================== 1. 训练与验证循环 ====================
    for epoch in tqdm(range(epoch_start_idx, args.num_epochs + 1)):
        average_loss = 0
        average_rec_loss = 0
        average_id_cross_loss = 0
        average_language_cross_loss = 0
        model.train()
        for batch in train_loader:
            batch_size = len(batch['seq'])
            uids = batch['uid'].to(args.device)
            seqs = batch['seq'].to(args.device)
            targets = batch['next'].to(args.device)
            optimizer.zero_grad()
            rec_loss, id_cross_loss, language_cross_loss = model.calculate_loss(
                uids, seqs, targets)
            loss = rec_loss + args.cross_lambda * (id_cross_loss + language_cross_loss)
            loss.backward()
            average_loss += loss.detach().cpu().item() / len(train_loader)
            average_rec_loss += rec_loss.detach().cpu().item() / len(train_loader)
            average_id_cross_loss += id_cross_loss.detach().cpu().item() / len(train_loader)
            average_language_cross_loss += language_cross_loss.detach().cpu().item() / len(train_loader)
            optimizer.step()
        print(
            "average_loss in epoch {} : {}; average_rec_loss: {}; average_id_cross_loss: {}; average_language_cross_loss: {}".format(
                epoch,
                average_loss,
                average_rec_loss,
                average_id_cross_loss,
                average_language_cross_loss,
            ))
        f.write(
            "average_loss in epoch {} : {}; average_rec_loss: {}; average_id_cross_loss: {}; average_language_cross_loss: {} \n".format(
                epoch,
                average_loss,
                average_rec_loss,
                average_id_cross_loss,
                average_language_cross_loss))
        f.flush()

        if epoch % 1 == 0:
            model.eval()
            with torch.no_grad():
                print('--------------------------VAL EVALUATE PHRASE --------------------------')
                hr_val, ndcg_val, mrr_val = evaluate(model, val_loader, args.device)

            write_log(f, "VAL", hr_val, ndcg_val, mrr_val)

            current_val_metrics['hr'] = hr_val[metric_index]
            current_val_metrics['ndcg'] = ndcg_val[metric_index]

            if strategy.is_better(epoch, current_val_metrics, best_val_metrics):
                best_val_metrics['hr'] = hr_val[metric_index]
                best_val_metrics['ndcg'] = ndcg_val[metric_index]
                best_epoch = epoch
                counter = 0  # 重置计数器
                print("best valid NDCG@{} is updated to {}, best valid HR@{} is updated to {}, at epoch {}".format(
                    map_k[metric_index], best_val_metrics['ndcg'], map_k[metric_index], best_val_metrics['hr'],
                    best_epoch))
                f.write(
                    "best valid NDCG@{} is updated to {}, best valid HR@{} is updated to {}, at epoch {}\n".format(
                        map_k[metric_index], best_val_metrics['ndcg'], map_k[metric_index], best_val_metrics['hr'],
                        best_epoch))

                best_state_dict = deepcopy(model.state_dict())
            else:
                counter += 1
                if counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
            print('----------------------------------------------------------------')
        f.flush()
        model.train()


    folder = args.dataset
    fname = args.model_name + '.pth'
    checkpoint_dir = os.path.join(args.checkpoints_path, args.model_name, folder, local_time)
    if not os.path.exists(checkpoint_dir):
        try:
            os.makedirs(checkpoint_dir)
        except:
            print()
    torch.save([model.kwargs, best_state_dict], os.path.join(checkpoint_dir, fname))
    print("训练完成，best_epoch:{}".format(best_epoch))
    f.write("训练完成，best_epoch:{}\n".format(best_epoch))


    print('-------------------------- STARTING FINAL TEST --------------------------')
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    model.eval()
    with torch.no_grad():
        print('--------------------------TEST EVALUATE PHRASE --------------------------')
        best_hr_test, best_ndcg_test, best_mrr_test = evaluate(model, test_loader, args.device)

    # 打印及记录最终测试结果
    print_log(best_hr_test, best_ndcg_test, best_mrr_test)
    write_log(f, "TEST", best_hr_test, best_ndcg_test, best_mrr_test)

    f.close()

    if args.experiment != "":
        records_root_path = r""
        experiment_root_path = os.path.join(records_root_path, args.dataset, args.model_name,args.experiment)
        if not os.path.isdir(experiment_root_path):
            os.makedirs(experiment_root_path)
        file_name = "1.txt"
        full_path = os.path.join(experiment_root_path, file_name)
        with open(full_path, 'a') as f:
            f.write("time: " + local_time + "\n")
            f.write("main args:" + "rec_lambda is {}; cross_lambda is {}; hidden_size is {}; n_heads is {};\n"
                    .format(args.rec_lambda,
                            args.cross_lambda,
                            args.hidden_size,
                            args.n_heads))
            write_log(f, "TEST", best_hr_test, best_ndcg_test, best_mrr_test)
            f.write('----------------------------------------------------\n')
    print("Done")
