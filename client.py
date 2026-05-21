from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


class FedAvgClient:
    def __init__(self, client_id: int, train_loader: DataLoader):
        self.client_id = client_id
        self.train_loader = train_loader

    @property
    def num_samples(self):
        return len(self.train_loader.dataset)

    def train(self, global_model, local_epochs: int, lr: float, device):
        model = deepcopy(global_model).to(device)
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)

        total_loss = 0.0
        total_samples = 0

        for _ in range(local_epochs):
            for x, y in self.train_loader:
                x = x.to(device)
                y = y.to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                optimizer.step()

                batch_size = y.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

        avg_loss = total_loss / max(total_samples, 1)
        state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        return state_dict, self.num_samples, avg_loss


def build_clients(train_dataset, client_indices, batch_size):
    clients = []
    for client_id, indices in enumerate(client_indices):
        subset = Subset(train_dataset, indices)
        loader = DataLoader(subset, batch_size=resolve_batch_size(batch_size, len(subset)), shuffle=True)
        clients.append(FedAvgClient(client_id=client_id, train_loader=loader))
    return clients


def resolve_batch_size(batch_size, dataset_size: int):
    if isinstance(batch_size, str):
        value = batch_size.strip().lower()
        if value in {"inf", "infinity", "full", "all"}:
            return dataset_size
        batch_size = int(value)

    if batch_size <= 0:
        return dataset_size
    return min(batch_size, dataset_size)
