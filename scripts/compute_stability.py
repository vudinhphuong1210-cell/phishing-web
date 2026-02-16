import json
import sys
import argparse
from pathlib import Path
from collections import defaultdict


def load_ground_truth(eval_dir):
    ground_truth = {}
    for fname, label in [("eval_blacklist.txt", True), ("eval_whitelist.txt", False)]:
        path = Path(eval_dir) / fname
        with open(path) as f:
            for line in f:
                url = line.strip()
                if url:
                    ground_truth[url.lower()] = label
    return ground_truth


def normalize_url(url):
    url = url.strip().lower()
    for prefix in ["https://", "http://", "www."]:
        if url.startswith(prefix):
            url = url[len(prefix):]
    return url.rstrip("/")


def extract_prediction(obj):
    url = obj.get("url", "")
    response = obj.get("response", "")

    if isinstance(response, str):
        try:
            resp_data = json.loads(response)
        except json.JSONDecodeError:
            return url, None
    elif isinstance(response, dict):
        resp_data = response
    else:
        return url, None

    is_scam = resp_data.get("is_scam")
    if is_scam is not None:
        return url, bool(is_scam)

    classification = resp_data.get("classification", "").lower()
    if classification in ("scam", "suspicious"):
        return url, True
    elif classification == "safe":
        return url, False
    return url, None


def compute_stability(run_files, ground_truth):
    url_results = defaultdict(list)

    for filepath in run_files:
        with open(filepath) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                url, pred = extract_prediction(obj)
                if pred is None:
                    continue
                norm_url = normalize_url(url)
                actual = ground_truth.get(norm_url)
                if actual is None:
                    for gt_url, gt_val in ground_truth.items():
                        if gt_url in norm_url or norm_url in gt_url:
                            actual = gt_val
                            break
                if actual is not None:
                    correct = (pred == actual)
                    url_results[norm_url].append(correct)

    total_runs = len(run_files)
    squared_pass_rates = []

    for url, results in url_results.items():
        if len(results) == total_runs:
            correct_count = sum(results)
            spr = (correct_count / total_runs) ** 2
            squared_pass_rates.append(spr)

    if not squared_pass_rates:
        return 0.0, 0

    avg_stability = sum(squared_pass_rates) / len(squared_pass_rates)
    return avg_stability, len(squared_pass_rates)


def main():
    parser = argparse.ArgumentParser(description="Compute squared pass rate stability across multiple runs")
    parser.add_argument("results_dir", help="Directory containing run JSONL files (e.g., gpt5_run0.jsonl, gpt5_run1.jsonl, gpt5_run2.jsonl)")
    parser.add_argument("--eval-dir", default=None, help="Directory containing ground truth files")
    parser.add_argument("--model", default=None, help="Model prefix to filter files (e.g., 'gpt5', 'gemini', 'claude')")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    eval_dir = args.eval_dir or str(base_dir / "data" / "evaluation")
    ground_truth = load_ground_truth(eval_dir)

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = base_dir / results_dir

    if args.model:
        models = [args.model]
    else:
        models = set()
        for f in results_dir.glob("*.jsonl"):
            name = f.stem
            parts = name.rsplit("_run", 1)
            if len(parts) == 2:
                models.add(parts[0])
        models = sorted(models)

    if not models:
        print(f"No model run files found in {results_dir}")
        print("Expected format: <model>_run0.jsonl, <model>_run1.jsonl, ...")
        sys.exit(1)

    for model in models:
        run_files = sorted(results_dir.glob(f"{model}_run*.jsonl"))
        if not run_files:
            print(f"No run files found for model: {model}")
            continue

        print(f"\nModel: {model} ({len(run_files)} runs)")
        for rf in run_files:
            print(f"  - {rf.name}")

        stability, n_urls = compute_stability(run_files, ground_truth)
        print(f"  Stability (squared pass rate): {stability:.4f} ({stability*100:.2f}%)")
        print(f"  URLs evaluated: {n_urls}")


if __name__ == "__main__":
    main()
