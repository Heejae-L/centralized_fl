import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset


def make_synthetic_dataset(
    num_samples: int,
    input_dim: int,
    num_classes: int,
    centers_seed: int,
    sample_seed: int,
):
    centers_generator = torch.Generator().manual_seed(centers_seed)
    sample_generator = torch.Generator().manual_seed(sample_seed)
    per_class = math.ceil(num_samples / num_classes)

    centers = torch.randn(num_classes, input_dim, generator=centers_generator) * 3.0
    features = []
    labels = []
    for class_id in range(num_classes):
        x = centers[class_id] + torch.randn(per_class, input_dim, generator=sample_generator)
        y = torch.full((per_class,), class_id, dtype=torch.long)
        features.append(x)
        labels.append(y)

    x = torch.cat(features, dim=0)[:num_samples]
    y = torch.cat(labels, dim=0)[:num_samples]
    perm = torch.randperm(num_samples, generator=sample_generator)
    return TensorDataset(x[perm], y[perm])


def build_datasets(args):
    if args.dataset == "synthetic":
        train_dataset = make_synthetic_dataset(
            num_samples=args.num_train,
            input_dim=args.input_dim,
            num_classes=args.num_classes,
            centers_seed=args.seed,
            sample_seed=args.seed + 1,
        )
        test_dataset = make_synthetic_dataset(
            num_samples=args.num_test,
            input_dim=args.input_dim,
            num_classes=args.num_classes,
            centers_seed=args.seed,
            sample_seed=args.seed + 10_000,
        )
        return train_dataset, test_dataset

    try:
        from torchvision import datasets, transforms
    except ImportError as exc:
        raise ImportError("torchvision is required for MNIST/CIFAR-10 experiments.") from exc

    data_root = Path(args.data_root).expanduser()
    if args.dataset == "mnist":
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        )
        return (
            datasets.MNIST(root=data_root, train=True, download=args.download, transform=transform),
            datasets.MNIST(root=data_root, train=False, download=args.download, transform=transform),
        )

    if args.dataset == "cifar10":
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(24),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]
        )
        test_transform = transforms.Compose(
            [
                transforms.CenterCrop(24),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]
        )
        return (
            datasets.CIFAR10(root=data_root, train=True, download=args.download, transform=train_transform),
            datasets.CIFAR10(root=data_root, train=False, download=args.download, transform=test_transform),
        )

    raise ValueError(f"Unsupported dataset: {args.dataset}")


def get_targets(dataset):
    if isinstance(dataset, TensorDataset):
        return dataset.tensors[1].numpy()
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets)
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels)
    raise ValueError("Cannot infer labels from dataset for partitioning.")


def iid_partition(num_samples: int, num_clients: int, seed: int):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(num_samples)
    return [part.tolist() for part in np.array_split(indices, num_clients)]


def dirichlet_partition(dataset, num_clients: int, alpha: float, seed: int):
    if alpha <= 0:
        raise ValueError("--alpha must be positive for dirichlet partitioning.")

    rng = np.random.default_rng(seed)
    labels = get_targets(dataset)
    client_indices = [[] for _ in range(num_clients)]

    for class_id in np.unique(labels):
        class_indices = np.where(labels == class_id)[0]
        rng.shuffle(class_indices)
        proportions = rng.dirichlet(np.full(num_clients, alpha))
        split_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
        for client_id, part in enumerate(np.split(class_indices, split_points)):
            client_indices[client_id].extend(part.tolist())

    move_one_sample_to_empty_clients(client_indices)
    for indices in client_indices:
        rng.shuffle(indices)
    return client_indices


def shard_partition(dataset, num_clients: int, num_shards: int, shards_per_client: int, seed: int):
    expected_shards = num_clients * shards_per_client
    if num_shards != expected_shards:
        raise ValueError(
            "--num-shards must equal --num-clients * --shards-per-client "
            f"for shard partitioning. Got {num_shards} vs {expected_shards}."
        )

    labels = get_targets(dataset)
    sorted_indices = np.argsort(labels, kind="stable")
    shard_size = len(sorted_indices) // num_shards
    if shard_size == 0:
        raise ValueError("Too many shards for the dataset size.")

    sorted_indices = sorted_indices[: shard_size * num_shards]
    shards = np.array_split(sorted_indices, num_shards)

    rng = np.random.default_rng(seed)
    shard_ids = rng.permutation(num_shards)
    client_indices = []
    for client_id in range(num_clients):
        assigned = shard_ids[client_id * shards_per_client : (client_id + 1) * shards_per_client]
        indices = np.concatenate([shards[shard_id] for shard_id in assigned])
        rng.shuffle(indices)
        client_indices.append(indices.tolist())

    return client_indices


def move_one_sample_to_empty_clients(client_indices):
    empty_clients = [i for i, indices in enumerate(client_indices) if not indices]
    for empty_client in empty_clients:
        donor = max(range(len(client_indices)), key=lambda i: len(client_indices[i]))
        client_indices[empty_client].append(client_indices[donor].pop())


def partition_dataset(dataset, args):
    if args.partition == "iid":
        return iid_partition(len(dataset), args.num_clients, args.seed)
    if args.partition == "dirichlet":
        return dirichlet_partition(dataset, args.num_clients, args.alpha, args.seed)
    if args.partition == "shard":
        return shard_partition(
            dataset=dataset,
            num_clients=args.num_clients,
            num_shards=args.num_shards,
            shards_per_client=args.shards_per_client,
            seed=args.seed,
        )
    raise ValueError(f"Unsupported partition: {args.partition}")
