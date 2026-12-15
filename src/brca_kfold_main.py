import copy
import csv
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from configuration.config_brca_mogonet import args
from datasets.brca_dataset import load_all_views, scale_by_train
from lib.model_develop_brca import train_base_multi_brca
from models.brca_baseline import BRCA_Baseline_Simple
from src.brca_multi_dataloader import brca_fold_dataloader


def seed_torch(seed=0):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(model_args, input_dims):
    """Same EDMBNET constructor as src/brca_mogonet_main.py. Widths come from the data."""
    return BRCA_Baseline_Simple(
        model_args,
        input_dims=input_dims,
        hidden_dim=256,
        num_classes=model_args.class_num,
    )


def _mean_std(values):
    arr = np.asarray(values, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std


def _metric_rows(fold_records, class_num):
    rows = []
    for name in ("accuracy", "f1_macro", "f1_weighted"):
        rows.append((name, [record[name] for record in fold_records]))
    for class_id in range(class_num):
        rows.append((
            "recall_class_{}".format(class_id),
            [float(record["recall_per_class"][class_id]) for record in fold_records],
        ))
    return rows


def write_summary(path, fold_records, class_num):
    rows = _metric_rows(fold_records, class_num)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        header = ["metric", "mean", "std"] + [
            "fold{}".format(i) for i in range(1, len(fold_records) + 1)
        ]
        writer.writerow(header)
        for name, values in rows:
            mean, std = _mean_std(values)
            writer.writerow([name, "{:.6f}".format(mean), "{:.6f}".format(std)] + [
                "{:.6f}".format(value) for value in values
            ])


def print_summary(fold_records, class_num):
    print("=" * 60)
    print("5-fold mean ± std (sample std across folds)")
    print("Checkpoint: highest test accuracy after epoch 5")
    print("=" * 60)
    for name, values in _metric_rows(fold_records, class_num):
        mean, std = _mean_std(values)
        print("{:<18} {:.4f} ± {:.4f}".format(name, mean, std))


def run_kfold(model_args, n_splits=5, seed=42):
    """Stratified k-fold on the pooled official train and test samples.

    Each fold fits StandardScaler on its training split only. The reported
    number for a fold is the test metric at the best accuracy checkpoint.
    """
    views, labels = load_all_views(
        model_args.data_root, miss_modal=getattr(model_args, "miss_modal", 0)
    )
    input_dims = [int(view.shape[1]) for view in views]
    classes, counts = np.unique(labels, return_counts=True)
    print("Samples: {}, feature dims: {}".format(len(labels), input_dims))
    print("Class counts: {}".format(dict(zip(classes.tolist(), counts.tolist()))))
    print("Stratified {}-fold, shuffle seed {}".format(n_splits, seed))

    too_small = [int(c) for c, n in zip(classes, counts) if n < n_splits]
    if too_small:
        raise ValueError(
            "Classes {} have fewer than {} samples, so stratified {}-fold is undefined.".format(
                too_small, n_splits, n_splits
            )
        )

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_records = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels), start=1):
        print("=" * 60)
        print("Fold {}/{}  train={}  test={}".format(fold, n_splits, len(train_idx), len(test_idx)))
        print("=" * 60)

        train_views, train_y, test_views, test_y = scale_by_train(
            views, labels, train_idx, test_idx
        )
        train_loader = brca_fold_dataloader(
            train_views,
            train_y,
            batch_size=model_args.batch_size,
            shuffle=True,
            drop_last=len(train_idx) >= model_args.batch_size,
        )
        test_loader = brca_fold_dataloader(
            test_views,
            test_y,
            batch_size=model_args.batch_size,
            shuffle=False,
            drop_last=False,
        )

        seed_torch(seed + fold)
        fold_args = copy.copy(model_args)
        fold_args.name = "{}_fold{}".format(model_args.name, fold)
        fold_args.retrain = False

        model = build_model(fold_args, input_dims)
        model.to(torch.device("cpu"))
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            filter(lambda param: param.requires_grad, model.parameters()),
            lr=fold_args.lr,
            weight_decay=fold_args.weight_decay,
        )
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
        record = train_base_multi_brca(
            model=model,
            cost=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            test_loader=test_loader,
            scheduler=scheduler,
            args=fold_args,
        )
        if record is None:
            raise RuntimeError("Fold {} produced no evaluation record.".format(fold))
        fold_records.append(record)

    if not os.path.exists(model_args.log_root):
        os.makedirs(model_args.log_root)
    summary_path = os.path.join(model_args.log_root, model_args.name + "_kfold_summary.csv")
    write_summary(summary_path, fold_records, int(model_args.class_num))
    print_summary(fold_records, int(model_args.class_num))
    print("Summary written to {}".format(summary_path))
    return fold_records


if __name__ == "__main__":
    seed = int(getattr(args, "seed", 42))
    n_splits = int(getattr(args, "n_splits", 5))
    run_kfold(args, n_splits=n_splits, seed=seed)
