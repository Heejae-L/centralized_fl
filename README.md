# Centralized FL

Minimal single-process federated learning experiments under `heejae/centralized_fl`.
The baseline method is FedAvg.

## Setup

```bash
cd /home/imes-server6/heejae/centralized_fl
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

The synthetic default only needs NumPy and PyTorch. MNIST/CIFAR-10 runs also need
`torchvision`; install it with the same CUDA wheel index as PyTorch.

## Basic Run

```bash
bash scripts/run_basic.sh
```

## FedAvg Check

```bash
bash scripts/check_fedavg.sh
```

The check script runs a small deterministic synthetic task and fails if the final
accuracy/loss does not meet the sanity threshold.

## FedAvg Paper-Style Runs

These scripts expose the core settings from McMahan et al. FedAvg:

- `C`: `--client-fraction`
- `E`: `--local-epochs`
- `B`: `--batch-size`
- `K`: `--num-clients`
- non-IID MNIST: `--partition shard --num-shards 200 --shards-per-client 2`

```bash
# MNIST 2NN, 100 clients, IID, C=0.1, E=1, B=10, target 97%
bash scripts/run_paper_mnist_2nn_iid.sh

# MNIST 2NN, paper pathological non-IID shard split, target 97%
bash scripts/run_paper_mnist_2nn_shard.sh

# MNIST CNN, IID, C=0.1, E=5, B=10, target 99%
bash scripts/run_paper_mnist_cnn_iid.sh

# MNIST CNN, paper pathological non-IID shard split, target 99%
bash scripts/run_paper_mnist_cnn_shard.sh

# CIFAR-10 CNN, IID, C=0.1, E=5, B=50, lr decay 0.99, target 85%
bash scripts/run_paper_cifar10_cnn_iid.sh
```

Override long-running defaults without editing files:

```bash
ROUNDS=5 LR=0.05 DEVICE=cuda bash scripts/run_paper_mnist_2nn_iid.sh
```

Every run creates one result directory:

```text
results/<run_name>/
  args.json
  metrics.csv
  summary.json
```

`metrics.csv` records round-level loss and accuracy. `summary.json` records the
final train loss, test loss, test accuracy, best accuracy, and the first round
that reached `--target-acc` when provided.

## Code Layout

- `main.py`: argument parsing, dataset split, result saving
- `server.py`: FedAvg server, client sampling, aggregation, evaluation
- `client.py`: client-side local training
- `models.py`: model definitions and model factory
- `datasets.py`: synthetic/MNIST/CIFAR-10 loading and IID/Dirichlet/shard splits
- `scripts/`: runnable shell scripts

## Main Arguments

```bash
python3 main.py \
  --dataset mnist \
  --download \
  --model mnist_2nn \
  --rounds 10 \
  --num-clients 100 \
  --client-fraction 0.1 \
  --local-epochs 1 \
  --batch-size 10 \
  --lr 0.1 \
  --partition iid \
  --target-acc 0.97 \
  --seed 0
```

Useful options:

- `--dataset synthetic|mnist|cifar10`
- `--partition iid|dirichlet|shard`
- `--model mlp|mnist_2nn|mnist_cnn|cifar10_cnn`
- `--alpha 0.5`
- `--num-shards 200`
- `--shards-per-client 2`
- `--rounds 10`
- `--num-clients 10`
- `--client-fraction 1.0`
- `--local-epochs 1`
- `--batch-size 64` or `--batch-size inf`
- `--lr 0.05`
- `--lr-decay 1.0`
- `--target-acc 0.97`
- `--output-dir results`
- `--run-name my_run`
