import json
import sys
import os
import argparse
from pathlib import Path
from collections import defaultdict


def load_ground_truth(eval_dir):
    blacklist_path = os.path.join(eval_dir, "eval_blacklist.txt")
    whitelist_path = os.path.join(eval_dir, "eval_whitelist.txt")

    ground_truth = {}
    with open(blacklist_path) as f:
        for line in f:
            url = line.strip()
            if url:
                ground_truth[url] = True
    with open(whitelist_path) as f:
        for line in f:
            url = line.strip()
            if url:
                ground_truth[url] = False
    return ground_truth


def parse_jsonl(filepath):
    results = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                results.append(obj)
            except json.JSONDecodeError:
                continue
    return results


def clean_response(response):
    import re
    text = response.strip()
    md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if md_match:
        return md_match.group(1)
    json_match = re.search(r'\{"is_scam"\s*:\s*(true|false)\s*\}', text)
    if json_match:
        return json_match.group(0)
    return text


def extract_prediction(obj):
    url = obj.get("url", "")
    response = obj.get("response", "")

    if isinstance(response, str):
        cleaned = clean_response(response)
        try:
            resp_data = json.loads(cleaned)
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


def normalize_url(url):
    url = url.strip().lower()
    for prefix in ["https://", "http://", "www."]:
        if url.startswith(prefix):
            url = url[len(prefix):]
    return url.rstrip("/")


def compute_metrics(ground_truth, predictions):
    tp = tn = fp = fn = 0
    matched = 0
    unmatched = 0

    gt_normalized = {normalize_url(k): v for k, v in ground_truth.items()}

    for url, pred in predictions:
        if pred is None:
            unmatched += 1
            continue

        norm_url = normalize_url(url)
        actual = gt_normalized.get(norm_url)
        if actual is None:
            for gt_url, gt_val in gt_normalized.items():
                if gt_url in norm_url or norm_url in gt_url:
                    actual = gt_val
                    break

        if actual is None:
            unmatched += 1
            continue

        matched += 1
        if actual and pred:
            tp += 1
        elif not actual and not pred:
            tn += 1
        elif not actual and pred:
            fp += 1
        elif actual and not pred:
            fn += 1

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0

    precision_phish = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_phish = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_phish = 2 * precision_phish * recall_phish / (precision_phish + recall_phish) if (precision_phish + recall_phish) > 0 else 0

    precision_legit = tn / (tn + fn) if (tn + fn) > 0 else 0
    recall_legit = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1_legit = 2 * precision_legit * recall_legit / (precision_legit + recall_legit) if (precision_legit + recall_legit) > 0 else 0

    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "total": total,
        "matched": matched,
        "unmatched": unmatched,
        "accuracy": accuracy,
        "phishing": {"precision": precision_phish, "recall": recall_phish, "f1": f1_phish},
        "legitimate": {"precision": precision_legit, "recall": recall_legit, "f1": f1_legit},
        "macro_precision": (precision_phish + precision_legit) / 2,
        "macro_recall": (recall_phish + recall_legit) / 2,
        "macro_f1": (f1_phish + f1_legit) / 2,
    }


def print_metrics(metrics, filename=""):
    prefix = f"[{filename}] " if filename else ""
    print(f"\n{prefix}Confusion Matrix:")
    print(f"  TP={metrics['tp']}  FN={metrics['fn']}")
    print(f"  FP={metrics['fp']}  TN={metrics['tn']}")
    print(f"  Total evaluated: {metrics['total']} (matched: {metrics['matched']}, unmatched: {metrics['unmatched']})")
    print(f"\n{prefix}Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"\n{prefix}Per-class metrics:")
    print(f"  Phishing   - P: {metrics['phishing']['precision']:.4f}  R: {metrics['phishing']['recall']:.4f}  F1: {metrics['phishing']['f1']:.4f}")
    print(f"  Legitimate - P: {metrics['legitimate']['precision']:.4f}  R: {metrics['legitimate']['recall']:.4f}  F1: {metrics['legitimate']['f1']:.4f}")
    print(f"  Macro Avg  - P: {metrics['macro_precision']:.4f}  R: {metrics['macro_recall']:.4f}  F1: {metrics['macro_f1']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate LLM phishing detection results")
    parser.add_argument("results_dir", help="Directory containing JSONL result files")
    parser.add_argument("--eval-dir", default=None, help="Directory containing eval_blacklist.txt and eval_whitelist.txt")
    parser.add_argument("--all", action="store_true", help="Evaluate all JSONL files in the directory")
    parser.add_argument("--file", default=None, help="Evaluate a specific JSONL file")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    eval_dir = args.eval_dir or str(base_dir / "data" / "evaluation")
    ground_truth = load_ground_truth(eval_dir)
    print(f"Loaded ground truth: {sum(1 for v in ground_truth.values() if v)} phishing, {sum(1 for v in ground_truth.values() if not v)} legitimate")

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = base_dir / results_dir

    if args.file:
        files = [results_dir / args.file]
    elif args.all:
        files = sorted(results_dir.glob("*.jsonl"))
    else:
        files = sorted(results_dir.glob("*.jsonl"))

    if not files:
        print(f"No JSONL files found in {results_dir}")
        sys.exit(1)

    all_metrics = []
    for filepath in files:
        data = parse_jsonl(str(filepath))
        predictions = [extract_prediction(obj) for obj in data]
        metrics = compute_metrics(ground_truth, predictions)
        print_metrics(metrics, filepath.name)
        all_metrics.append((filepath.name, metrics))

    if len(all_metrics) > 1:
        avg_acc = sum(m["accuracy"] for _, m in all_metrics) / len(all_metrics)
        print(f"\n{'='*60}")
        print(f"Average accuracy across {len(all_metrics)} files: {avg_acc:.4f} ({avg_acc*100:.2f}%)")


if __name__ == "__main__":
    main()
