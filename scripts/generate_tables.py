import json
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


def compute_all_metrics(run_files, ground_truth):
    gt_normalized = {normalize_url(k): v for k, v in ground_truth.items()}

    per_run_metrics = []
    url_results = defaultdict(list)

    for filepath in run_files:
        tp = tn = fp = fn = 0
        times = []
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

                t = obj.get("time_taken")
                if t is not None:
                    times.append(float(t))

                norm_url = normalize_url(url)
                actual = gt_normalized.get(norm_url)
                if actual is None:
                    for gt_url, gt_val in gt_normalized.items():
                        if gt_url in norm_url or norm_url in gt_url:
                            actual = gt_val
                            break
                if actual is None:
                    continue

                correct = (pred == actual)
                url_results[norm_url].append(correct)

                if actual and pred:
                    tp += 1
                elif not actual and not pred:
                    tn += 1
                elif not actual and pred:
                    fp += 1
                else:
                    fn += 1

        total = tp + tn + fp + fn
        acc = (tp + tn) / total if total > 0 else 0
        avg_time = sum(times) / len(times) if times else 0
        per_run_metrics.append({"tp": tp, "tn": tn, "fp": fp, "fn": fn, "accuracy": acc, "avg_latency": avg_time})

    total_runs = len(run_files)
    squared_pass_rates = []
    for url, results in url_results.items():
        if len(results) == total_runs:
            correct_count = sum(results)
            spr = (correct_count / total_runs) ** 2
            squared_pass_rates.append(spr)
    stability = sum(squared_pass_rates) / len(squared_pass_rates) if squared_pass_rates else 0

    avg_acc = sum(m["accuracy"] for m in per_run_metrics) / len(per_run_metrics) if per_run_metrics else 0
    avg_latency = sum(m["avg_latency"] for m in per_run_metrics) / len(per_run_metrics) if per_run_metrics else 0

    best = max(per_run_metrics, key=lambda m: m["accuracy"]) if per_run_metrics else {"tp": 0, "tn": 0, "fp": 0, "fn": 0}

    return {
        "accuracy": avg_acc,
        "stability": stability,
        "avg_latency": avg_latency,
        "best_run": best,
        "per_run": per_run_metrics,
    }


def generate_latex_table1(model_metrics):
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Operational performance of LLMs.}")
    lines.append(r"\resizebox{\linewidth}{!}{")
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\toprule")
    lines.append(r"Model & Accuracy (\%) & Cost per prompt (\$) & Avg. Latency (s) & Stability (\%) & Security (\%) \\")
    lines.append(r"\midrule")
    for name, m in model_metrics.items():
        acc = m["accuracy"] * 100
        stab = m["stability"] * 100
        lat = m["avg_latency"]
        lines.append(f"{name} & {acc:.2f} & -- & {lat:.2f} & {stab:.2f} & -- \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\label{tab:results}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def generate_latex_confusion(model_name, metrics):
    best = metrics["best_run"]
    tp, tn, fp, fn = best["tp"], best["tn"], best["fp"], best["fn"]
    n = tp + tn + fp + fn
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(f"\\caption{{Confusion matrix for {model_name} (n = {n:,}).}}")
    lines.append(r"\begin{tabular}{lcc}")
    lines.append(r"\toprule")
    lines.append(r" & Predicted Phishing & Predicted Legitimate \\")
    lines.append(r"\midrule")
    lines.append(f"Actual Phishing (n={tp+fn:,}) & {tp:,} (TP) & {fn:,} (FN) \\\\")
    lines.append(f"Actual Legitimate (n={fp+tn:,}) & {fp:,} (FP) & {tn:,} (TN) \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(f"\\label{{tab:confusion_{model_name.lower().replace(' ', '_')}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def generate_latex_prf1(model_name, metrics):
    best = metrics["best_run"]
    tp, tn, fp, fn = best["tp"], best["tn"], best["fp"], best["fn"]

    p_phish = tp / (tp + fp) if (tp + fp) > 0 else 0
    r_phish = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_phish = 2 * p_phish * r_phish / (p_phish + r_phish) if (p_phish + r_phish) > 0 else 0

    p_legit = tn / (tn + fn) if (tn + fn) > 0 else 0
    r_legit = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1_legit = 2 * p_legit * r_legit / (p_legit + r_legit) if (p_legit + r_legit) > 0 else 0

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(f"\\caption{{Classification metrics for {model_name}.}}")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r" & Precision (\%) & Recall (\%) & F1-score (\%) \\")
    lines.append(r"\midrule")
    lines.append(f"Phishing & {p_phish*100:.2f} & {r_phish*100:.2f} & {f1_phish*100:.2f} \\\\")
    lines.append(f"Legitimate & {p_legit*100:.2f} & {r_legit*100:.2f} & {f1_legit*100:.2f} \\\\")
    lines.append(r"\midrule")
    macro_p = (p_phish + p_legit) / 2
    macro_r = (r_phish + r_legit) / 2
    macro_f1 = (f1_phish + f1_legit) / 2
    lines.append(f"Macro Average & {macro_p*100:.2f} & {macro_r*100:.2f} & {macro_f1*100:.2f} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(f"\\label{{tab:prf1_{model_name.lower().replace(' ', '_')}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from evaluation results")
    parser.add_argument("results_dir", help="Directory containing result JSONL files")
    parser.add_argument("--eval-dir", default=None, help="Directory containing ground truth files")
    parser.add_argument("--output", default=None, help="Output file for LaTeX tables")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    eval_dir = args.eval_dir or str(base_dir / "data" / "evaluation")
    ground_truth = load_ground_truth(eval_dir)

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = base_dir / results_dir

    models = {}
    for f in sorted(results_dir.glob("*.jsonl")):
        name = f.stem
        parts = name.rsplit("_run", 1)
        if len(parts) == 2:
            model_key = parts[0]
        else:
            model_key = name
        models.setdefault(model_key, []).append(f)

    MODEL_DISPLAY = {
        "gpt5": "GPT-5",
        "gemini": "Gemini 2.5 Pro",
        "claude": "Claude Sonnet 4",
    }

    all_model_metrics = {}
    for model_key, files in models.items():
        display_name = MODEL_DISPLAY.get(model_key, model_key)
        metrics = compute_all_metrics(files, ground_truth)
        all_model_metrics[display_name] = metrics

    output_lines = []

    output_lines.append("% Table 1: Operational Performance")
    output_lines.append(generate_latex_table1(all_model_metrics))
    output_lines.append("")

    for name, metrics in all_model_metrics.items():
        output_lines.append(f"% Confusion Matrix: {name}")
        output_lines.append(generate_latex_confusion(name, metrics))
        output_lines.append("")
        output_lines.append(f"% P/R/F1: {name}")
        output_lines.append(generate_latex_prf1(name, metrics))
        output_lines.append("")

    result = "\n".join(output_lines)

    if args.output:
        with open(args.output, "w") as f:
            f.write(result)
        print(f"LaTeX tables written to {args.output}")
    else:
        print(result)


if __name__ == "__main__":
    main()
