import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from client import build_clients
from datasets import build_datasets, partition_dataset
from models import build_model, count_parameters
from server import FedAvgServer


def parse_args():
    parser = argparse.ArgumentParser(description="FedAvg baseline with paper-style settings")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "mnist", "cifar10"])
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--num-train", type=int, default=2000)
    parser.add_argument("--num-test", type=int, default=500)
    parser.add_argument("--input-dim", type=int, default=20)
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument(
        "--model",
        type=str,
        default="mlp",
        choices=["mlp", "mnist_2nn", "mnist_cnn", "cifar10_cnn"],
    )

    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--partition", type=str, default="iid", choices=["iid", "dirichlet", "shard"])
    parser.add_argument("--alpha", type=float, default=0.5, help="Dirichlet alpha for non-IID split")
    parser.add_argument("--num-shards", type=int, default=200)
    parser.add_argument("--shards-per-client", type=int, default=2)
    parser.add_argument("--client-fraction", type=float, default=1.0)

    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument(
        "--batch-size",
        type=str,
        default="64",
        help='Local batch size B. Use "inf" or "full" for full local batch.',
    )
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--lr-decay", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--target-acc", type=float, default=None)

    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--run-name", type=str, default=None)

    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    return torch.device(device_arg)


def save_metrics_csv(path: Path, rows):
    fieldnames = ["round", "train_loss", "test_loss", "test_acc", "num_selected_clients", "lr"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    run_name = args.run_name or datetime.now().strftime("fedavg_%Y%m%d_%H%M%S")
    result_dir = Path(args.output_dir) / run_name
    result_dir.mkdir(parents=True, exist_ok=False)

    train_dataset, test_dataset = build_datasets(args)
    client_indices = partition_dataset(train_dataset, args)
    clients = build_clients(train_dataset, client_indices, args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    model = build_model(
        model_name=args.model,
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        num_classes=args.num_classes,
    )
    print(
        f"dataset={args.dataset} model={args.model} params={count_parameters(model)} "
        f"clients={args.num_clients} C={args.client_fraction} "
        f"E={args.local_epochs} B={args.batch_size} partition={args.partition}"
    )
    server = FedAvgServer(model=model, clients=clients, test_loader=test_loader, args=args, device=device)
    metrics_rows = server.fit()

    metrics_path = result_dir / "metrics.csv"
    save_metrics_csv(metrics_path, metrics_rows)

    final = metrics_rows[-1]
    best = max(metrics_rows, key=lambda row: row["test_acc"])
    target_round = None
    if args.target_acc is not None:
        for row in metrics_rows:
            if row["test_acc"] >= args.target_acc:
                target_round = row["round"]
                break

    summary = {
        "run_name": run_name,
        "result_dir": str(result_dir),
        "final_round": final["round"],
        "final_train_loss": final["train_loss"],
        "final_test_loss": final["test_loss"],
        "final_test_acc": final["test_acc"],
        "best_round": best["round"],
        "best_test_loss": best["test_loss"],
        "best_test_acc": best["test_acc"],
        "target_acc": args.target_acc,
        "target_round": target_round,
        "num_model_parameters": count_parameters(model),
        "args": vars(args),
    }
    with (result_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    with (result_dir / "args.json").open("w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"RESULT_DIR={result_dir}")
    print(f"FINAL_TEST_ACC={final['test_acc']:.4f}")
    print(f"FINAL_TEST_LOSS={final['test_loss']:.4f}")
    print(f"BEST_TEST_ACC={best['test_acc']:.4f} at round={best['round']}")
    if args.target_acc is not None:
        print(f"TARGET_ACC={args.target_acc:.4f} TARGET_ROUND={target_round}")


if __name__ == "__main__":
    main()
