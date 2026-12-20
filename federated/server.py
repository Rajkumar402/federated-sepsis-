"""Flower FedAvg server & strategy with weighted metric aggregation and logging.

Can be run standalone for multi-process networked federated learning:
    python -m federated.server --num-rounds 10 --min-clients 3 --server-address 127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import flwr as fl  # type: ignore
    from flwr.common import Metrics, Parameters, parameters_to_ndarrays  # type: ignore
    from flwr.server.strategy import FedAvg  # type: ignore

    HAS_FLWR = True
except ImportError:  # pragma: no cover
    HAS_FLWR = False
    Metrics = Dict  # type: ignore
    Parameters = object  # type: ignore
    FedAvg = object  # type: ignore

from config import RESULTS_DIR


def weighted_average_metrics(metrics: List[Tuple[int, Dict[str, float]]]) -> Dict[str, float]:
    """Aggregate client scalar metrics weighted by each hospital's sample count."""
    if not metrics:
        return {}
    total = sum(n for n, _ in metrics)
    keys = [k for k in metrics[0][1].keys() if k != "hospital_id"]
    agg: Dict[str, float] = {}
    for k in keys:
        vals = [(n, m[k]) for n, m in metrics if k in m and not np.isnan(m[k])]
        if vals:
            w_sum = sum(n for n, _ in vals)
            agg[k] = float(sum(n * v for n, v in vals) / max(w_sum, 1))
        else:
            agg[k] = float("nan")
    agg["total_examples"] = float(total)
    return agg


class LoggingFedAvg(FedAvg):  # type: ignore[misc]
    """FedAvg strategy that appends per-round metrics and tracks final weights."""

    def __init__(
        self,
        log_path: Optional[Path] = None,
        local_epochs: int = 2,
        lr: float = 1e-3,
        **kwargs,
    ) -> None:
        super().__init__(
            fit_metrics_aggregation_fn=weighted_average_metrics,
            evaluate_metrics_aggregation_fn=weighted_average_metrics,
            on_fit_config_fn=lambda rnd: {"server_round": rnd, "local_epochs": local_epochs, "lr": lr},
            **kwargs,
        )
        self.log_path = log_path
        self.round_history: List[Dict[str, object]] = []
        self.latest_parameters: Optional[List[np.ndarray]] = None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("", encoding="utf-8")

    def aggregate_fit(self, server_round, results, failures):
        aggregated_params, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )
        if aggregated_params is not None:
            self.latest_parameters = parameters_to_ndarrays(aggregated_params)
        record = {
            "round": int(server_round),
            "phase": "fit",
            "metrics": aggregated_metrics or {},
            "num_clients": len(results),
            "num_failures": len(failures),
        }
        self.round_history.append(record)
        self._append_log(record)
        return aggregated_params, aggregated_metrics

    def aggregate_evaluate(self, server_round, results, failures):
        loss, aggregated_metrics = super().aggregate_evaluate(
            server_round, results, failures
        )
        record = {
            "round": int(server_round),
            "phase": "evaluate",
            "loss": float(loss) if loss is not None else float("nan"),
            "metrics": aggregated_metrics or {},
            "num_clients": len(results),
        }
        self.round_history.append(record)
        self._append_log(record)
        if aggregated_metrics:
            print(
                f"[FL Round {server_round:02d}] "
                f"val_loss={record['loss']:.4f} | "
                f"val_auroc={aggregated_metrics.get('val_auroc', float('nan')):.4f} | "
                f"val_auprc={aggregated_metrics.get('val_auprc', float('nan')):.4f} | "
                f"val_brier={aggregated_metrics.get('val_brier', float('nan')):.4f}"
            )
        return loss, aggregated_metrics

    def _append_log(self, record: Dict[str, object]) -> None:
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the standalone Flower FedAvg server.")
    parser.add_argument("--server-address", type=str, default="127.0.0.1:8080")
    parser.add_argument("--num-rounds", type=int, default=10)
    parser.add_argument("--min-clients", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-dir", type=Path, default=RESULTS_DIR / "standalone_fl")
    return parser.parse_args()


def main() -> None:
    if not HAS_FLWR:
        raise ImportError("Flower (`flwr`) is not installed. Run `pip install flwr`.")
    args = parse_args()
    strategy = LoggingFedAvg(
        log_path=args.log_dir / "round_metrics.jsonl",
        local_epochs=args.local_epochs,
        lr=args.lr,
        min_fit_clients=args.min_clients,
        min_evaluate_clients=args.min_clients,
        min_available_clients=args.min_clients,
    )
    fl.server.start_server(
        server_address=args.server_address,
        config=fl.server.ServerConfig(num_rounds=args.num_rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    main()
