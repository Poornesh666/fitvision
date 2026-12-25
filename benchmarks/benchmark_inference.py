import os

# Match production thread configuration
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
import json
import gc
import argparse
import statistics
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser()
parser.add_argument(
    "--engine",
    choices=["torch", "numpy"],
    required=True
)
args = parser.parse_args()

process = psutil.Process(os.getpid())


def memory_mb():
    return process.memory_info().rss / (1024 ** 2)


baseline_memory = memory_mb()
start = time.perf_counter()

import numpy as np

ARTIFACTS = ROOT / "ml_artifacts" / "calorie_burn"

if args.engine == "torch":
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

import_time = time.perf_counter() - start
import_memory = memory_mb()

start = time.perf_counter()

if args.engine == "torch":

    class CalorieANN(nn.Module):

        def __init__(self):
            super().__init__()

            self.fc1 = nn.Linear(7, 128)
            self.fc2 = nn.Linear(128, 64)
            self.fc3 = nn.Linear(64, 1)

        def forward(self, x):

            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))

            return self.fc3(x)

    model = CalorieANN()

    model.load_state_dict(
        torch.load(
            ROOT / "benchmarks" / "calorie_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    with np.load(ARTIFACTS / "scaler.npz") as scaler:
        mean = scaler["mean"]
        scale = scaler["scale"]

    @torch.inference_mode()
    def predict(batch):

        x = ((batch - mean) / scale).astype(np.float32)

        tensor = torch.from_numpy(x)

        return model(tensor).numpy()

else:

    from app.ml.predictor import CaloriePredictor

    model = CaloriePredictor(str(ARTIFACTS))

    def predict(batch):
        return model._forward(batch)


load_time = time.perf_counter() - start

single_input = np.array(
    [[1, 25, 175, 70, 20, 95, 39.5]],
    dtype=np.float64
)

batch_input = np.repeat(single_input, 1024, axis=0)

# Warm-up
for _ in range(100):
    predict(single_input)
    predict(batch_input)

gc.collect()

ready_memory = memory_mb()


def benchmark(data, iterations):

    timings = []

    for _ in range(iterations):

        start = time.perf_counter_ns()

        predict(data)

        end = time.perf_counter_ns()

        timings.append((end - start) / 1_000_000)

    return {
        "median_ms": statistics.median(timings),
        "mean_ms": statistics.mean(timings),
        "p95_ms": float(np.percentile(timings, 95))
    }


single_result = benchmark(single_input, 5000)
batch_result = benchmark(batch_input, 1000)

prediction = float(predict(single_input)[0][0])

results = {
    "engine": args.engine,
    "baseline_memory_mib": baseline_memory,
    "post_import_memory_mib": import_memory,
    "ready_memory_mib": ready_memory,
    "runtime_overhead_mib": ready_memory - baseline_memory,
    "import_time_seconds": import_time,
    "model_load_time_seconds": load_time,
    "single_sample": single_result,
    "batch_1024": batch_result,
    "prediction": prediction
}

print(json.dumps(results, indent=4))