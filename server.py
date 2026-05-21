import math

import numpy as np
import torch
import torch.nn.functional as F


class FedAvgServer:
    def __init__(self, model, clients, test_loader, args, device):
        self.model = model.to(device)
        self.clients = clients
        self.test_loader = test_loader
        self.args = args
        self.device = device

    def choose_clients(self, round_idx: int):
        if not (0 < self.args.client_fraction <= 1):
            raise ValueError("--client-fraction must be in (0, 1].")

        num_selected = max(1, int(math.ceil(len(self.clients) * self.args.client_fraction)))
        rng = np.random.default_rng(self.args.seed + round_idx)
        return rng.choice(len(self.clients), size=num_selected, replace=False).tolist()

    def train_round(self, round_idx: int):
        selected_client_ids = self.choose_clients(round_idx)
        lr = self.args.lr * (self.args.lr_decay ** (round_idx - 1))

        client_states = []
        client_sizes = []
        weighted_losses = []
        for client_id in selected_client_ids:
            state, size, loss = self.clients[client_id].train(
                global_model=self.model,
                local_epochs=self.args.local_epochs,
                lr=lr,
                device=self.device,
            )
            client_states.append(state)
            client_sizes.append(size)
            weighted_losses.append(loss * size)

        new_state = self.fedavg(client_states, client_sizes)
        self.model.load_state_dict(new_state)

        train_loss = sum(weighted_losses) / max(sum(client_sizes), 1)
        return train_loss, len(selected_client_ids), lr

    @staticmethod
    def fedavg(client_states, client_sizes):
        total_size = float(sum(client_sizes))
        averaged = {}

        for key in client_states[0]:
            first_value = client_states[0][key]
            if not torch.is_floating_point(first_value):
                averaged[key] = first_value
                continue

            averaged[key] = sum(
                state[key] * (size / total_size)
                for state, size in zip(client_states, client_sizes)
            )

        return averaged

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for x, y in self.test_loader:
            x = x.to(self.device)
            y = y.to(self.device)
            logits = self.model(x)
            loss = F.cross_entropy(logits, y)
            pred = logits.argmax(dim=1)

            batch_size = y.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (pred == y).sum().item()
            total_samples += batch_size

        return {
            "loss": total_loss / max(total_samples, 1),
            "acc": total_correct / max(total_samples, 1),
        }

    def fit(self):
        metrics_rows = []

        initial_eval = self.evaluate()
        print(
            f"round=0 train_loss=nan test_loss={initial_eval['loss']:.4f} "
            f"test_acc={initial_eval['acc']:.4f}"
        )

        for round_idx in range(1, self.args.rounds + 1):
            train_loss, num_selected_clients, lr = self.train_round(round_idx)

            if round_idx % self.args.eval_every == 0 or round_idx == self.args.rounds:
                test_metrics = self.evaluate()
                row = {
                    "round": round_idx,
                    "train_loss": train_loss,
                    "test_loss": test_metrics["loss"],
                    "test_acc": test_metrics["acc"],
                    "num_selected_clients": num_selected_clients,
                    "lr": lr,
                }
                metrics_rows.append(row)
                print(
                    f"round={round_idx} train_loss={train_loss:.4f} "
                    f"test_loss={test_metrics['loss']:.4f} "
                    f"test_acc={test_metrics['acc']:.4f} lr={lr:.6f}"
                )

        return metrics_rows
