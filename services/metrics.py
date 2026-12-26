"""Minimal, thread-safe Prometheus text-format exporter (zero extra pip packages)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

LATENCY_BUCKETS_MS = [10, 25, 50, 100, 150, 250, 500, 1000]


class PrometheusMetrics:
    """Tracks scoring throughput, alert count, latency histogram, and PSI drift gauges."""

    def __init__(self, drift_report_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.alerts_total = 0
        self.latency_bucket_counts = [0 for _ in LATENCY_BUCKETS_MS]
        self.latency_sum_ms = 0.0
        self.latency_count = 0
        self.fraud_prob_sum = 0.0
        self.fraud_prob_count = 0
        self.drift_report_path = drift_report_path

    def observe_score(self, latency_ms: float, fraud_prob: float, is_alert: bool) -> None:
        with self._lock:
            self.requests_total += 1
            if is_alert:
                self.alerts_total += 1
            self.latency_sum_ms += latency_ms
            self.latency_count += 1
            for i, bound in enumerate(LATENCY_BUCKETS_MS):
                if latency_ms <= bound:
                    self.latency_bucket_counts[i] += 1
            self.fraud_prob_sum += fraud_prob
            self.fraud_prob_count += 1

    def render_prometheus(self) -> str:
        lines = [
            "# HELP finguard_requests_total Total transactions scored via /score",
            "# TYPE finguard_requests_total counter",
            f"finguard_requests_total {self.requests_total}",
            "# HELP finguard_alerts_total Total fraud alerts raised",
            "# TYPE finguard_alerts_total counter",
            f"finguard_alerts_total {self.alerts_total}",
            "# HELP finguard_score_latency_ms Scoring latency histogram in milliseconds",
            "# TYPE finguard_score_latency_ms histogram",
        ]
        with self._lock:
            for bound, count in zip(LATENCY_BUCKETS_MS, self.latency_bucket_counts):
                lines.append(f'finguard_score_latency_ms_bucket{{le="{bound}"}} {count}')
            lines.append(f'finguard_score_latency_ms_bucket{{le="+Inf"}} {self.latency_count}')
            lines.append(f"finguard_score_latency_ms_sum {self.latency_sum_ms:.3f}")
            lines.append(f"finguard_score_latency_ms_count {self.latency_count}")

            avg_prob = (self.fraud_prob_sum / self.fraud_prob_count) if self.fraud_prob_count else 0.0
            lines.extend(
                [
                    "# HELP finguard_avg_fraud_prob Mean predicted fraud probability seen live",
                    "# TYPE finguard_avg_fraud_prob gauge",
                    f"finguard_avg_fraud_prob {avg_prob:.6f}",
                ]
            )

        if self.drift_report_path and Path(self.drift_report_path).exists():
            try:
                with open(self.drift_report_path, "r", encoding="utf-8") as f:
                    report = json.load(f)
                lines.append("# HELP finguard_feature_drift_psi Offline PSI drift vs training split")
                lines.append("# TYPE finguard_feature_drift_psi gauge")
                for item in report.get("features", []):
                    feat = item["feature"]
                    lines.append(f'finguard_feature_drift_psi{{feature="{feat}",split="val"}} {item["psi_train_vs_val"]}')
                    lines.append(f'finguard_feature_drift_psi{{feature="{feat}",split="test"}} {item["psi_train_vs_test"]}')
            except Exception:
                pass

        return "\n".join(lines) + "\n"
