import numpy as np
import flwr as fl
from flwr.server.strategy import FedAvg
from typing import List, Tuple, Dict, Union
from flwr.common import Metrics

# --- METRIC AGGREGATION FUNCTIONS (FOR LOGGING) ---
def weighted_mse(metrics: List[Tuple[int, Metrics]]) -> float:
    """Calculate weighted MSE."""
    num_total_examples = sum([num_examples for num_examples, _ in metrics])
    if num_total_examples == 0:
        return 0.0
    weighted_sum = sum([num_examples * m.get("mse", 0.0) for num_examples, m in metrics])
    return weighted_sum / num_total_examples

def weighted_mae(metrics: List[Tuple[int, Metrics]]) -> float:
    """Calculate weighted MAE."""
    num_total_examples = sum([num_examples for num_examples, _ in metrics])
    if num_total_examples == 0:
        return 0.0
    weighted_sum = sum([num_examples * m.get("mae", 0.0) for num_examples, m in metrics])
    return weighted_sum / num_total_examples

def weighted_rmse(metrics: List[Tuple[int, Metrics]]) -> float:
    """Calculate weighted RMSE based on MSE."""
    mse = weighted_mse([(num_examples, m) for num_examples, m in metrics])
    return np.sqrt(mse)

def weighted_r2(metrics: List[Tuple[int, Metrics]]) -> float:
    """Aggregate R² score across clients (simple mean)."""
    r2_scores = [m.get("r2", 0.0) for _, m in metrics]
    if not r2_scores:
        return 0.0
    return np.mean(r2_scores)

def aggregate_metrics_fn(metrics: List[Tuple[int, Metrics]]) -> Dict[str, Union[float, int]]:
    """Aggregate evaluation metrics."""
    print("Metrics received for aggregation:", metrics)
    return {
        "mse": weighted_mse(metrics),
        "mae": weighted_mae(metrics),
        "rmse": weighted_rmse(metrics),
        "r2": weighted_r2(metrics)
    }

# --- SERVER STRATEGY (SIMPLE FedAvg) ---
# This is the standard FedAvg strategy.
# It aggregates model parameters weighted by `num_examples` (data size).
# We use this simple server because the "attention" logic is on the clients.
strategy = FedAvg(
    fit_metrics_aggregation_fn=aggregate_metrics_fn,
    evaluate_metrics_aggregation_fn=aggregate_metrics_fn,
    min_available_clients=7,
    min_fit_clients=7,
    min_evaluate_clients=7,
)

# --- START SERVER ---
if __name__ == "__main__":
    print("Starting Server (Experiment 2: Client-Side Attention)")
    fl.server.start_server(
        server_address="0.0.0.0:8081",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy
    )