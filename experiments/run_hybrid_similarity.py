"""Evaluate one image-similarity setting and collect paired predictions."""

import argparse
import csv
import importlib
import json
from pathlib import Path
import sys
import time

import torch

from run_main_results import ROOT, git, sha256

MIXES = {"raw": 0.0, "hybrid": 0.5, "reweighted": 1.0}
IMAGE_NEIGHBORS = 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("DTD", "eurosat"), required=True)
    parser.add_argument("--variant", choices=MIXES, required=True)
    parser.add_argument("--features-path", type=Path, default=ROOT / "features")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT))
    ecalp = importlib.import_module("main")
    propagation = importlib.import_module("utils.iterative_label_propagation")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.dataset}.{args.variant}"
    predictions_path = args.output_dir / f"{prefix}.csv"
    metadata_path = args.output_dir / f"{prefix}.json"
    if predictions_path.exists() or metadata_path.exists():
        parser.error(f"results already exist for {prefix}")

    feature_path = args.features_path / "fine_grained" / "RN" / f"{args.dataset}.pt"
    features = torch.load(feature_path, map_location="cpu", weights_only=True)
    labels = features["labels"].reshape(-1).tolist()
    num_classes = len(features["text_features"])
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    observed_neighbors = torch.full((len(labels), IMAGE_NEIGHBORS), -1, dtype=torch.long, device=device)
    predictions = []
    predict = ecalp.iterative_label_propagation
    expand = propagation.dynamic_graph_expansion

    def observe_prediction(*call_args, **call_kwargs):
        result = predict(*call_args, **call_kwargs)
        predictions.append(result.argmax(dim=1))
        return result

    def observe_neighbors(images, *call_args, **call_kwargs):
        indices, scores = expand(images, *call_args, **call_kwargs)
        count = min(IMAGE_NEIGHBORS, len(images))
        observed_neighbors[len(predictions), :count].copy_(indices[-1, :count])
        return indices, scores

    if cuda:
        torch.cuda.synchronize()
    ecalp.iterative_label_propagation = observe_prediction
    propagation.dynamic_graph_expansion = observe_neighbors
    start = time.perf_counter()
    try:
        ecalp.main(argparse.Namespace(
            datasets=args.dataset, features_path=str(args.features_path),
            task="fine_grained", clip_model="RN", mode="ZS", num_shots=0,
            k_text=3, k_image=IMAGE_NEIGHBORS, k_fewshot=8, gamma=10.0, alpha=1.0,
            num_iterations=3, output_file=None, disable_image_image_edges=False,
            context_reweight_mix=MIXES[args.variant],
        ))
        if cuda:
            torch.cuda.synchronize()
    finally:
        ecalp.iterative_label_propagation = predict
        propagation.dynamic_graph_expansion = expand
    seconds = time.perf_counter() - start

    predictions = torch.cat(predictions).cpu().tolist()
    neighbors = (observed_neighbors.cpu() - num_classes).tolist()
    if len(predictions) != len(labels):
        raise RuntimeError("Observed prediction count differs from the label count")

    with predictions_path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_index", "label", "prediction", "correct", "historical_neighbors"))
        for index, (truth, prediction, nearest) in enumerate(zip(labels, predictions, neighbors)):
            historical = " ".join(str(n) for n in nearest if 0 <= n < index)
            writer.writerow((index, truth, prediction, int(truth == prediction), historical))

    correct = sum(truth == prediction for truth, prediction in zip(labels, predictions))
    metadata = dict(
        dataset=args.dataset, variant=args.variant, context_reweight_mix=MIXES[args.variant],
        samples=len(labels), correct=correct, accuracy_percent=100 * correct / len(labels),
        wall_seconds=seconds, device=torch.cuda.get_device_name(0) if cuda else "cpu",
        torch=torch.__version__, commit=git("rev-parse", "HEAD"), feature_sha256=sha256(feature_path),
        predictions_sha256=sha256(predictions_path),
        timing="ECALP main wall time including feature loading and paired observations.",
    )
    with metadata_path.open("x") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
