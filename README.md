# LLM-Based Phishing Detection Evaluation

Evaluation scripts and results for the paper: *"Leveraging Large Language Models for Automated Online Fraud Detection: A Case Study in Vietnam"* (ICITAI 2026)

## Repository Structure

```
├── data/
│   ├── evaluation/
│   │   ├── eval_blacklist.txt          # 1,406 phishing URLs (eval set)
│   │   └── eval_whitelist.txt          # 1,043 legitimate URLs (eval set)
│   └── results/
│       ├── reasoning_off/              # 3 runs per model, reasoning disabled
│       │   ├── gpt5_run{0,1,2}.jsonl
│       │   ├── gemini_run{0,1,2}.jsonl
│       │   └── claude_run{0,1,2}.jsonl
│       └── reasoning_on/              # Runs with reasoning enabled
├── scripts/
│   ├── evaluate.py                     # Compute accuracy, P/R/F1, confusion matrix
│   ├── compute_stability.py            # Squared pass rate across 3 runs
│   ├── run_inference.py                # Re-run LLM evaluation (requires API keys)
│   └── generate_tables.py             # Generate LaTeX tables
├── prompts/
│   └── detection_prompt.txt            # Exact prompt template from paper
├── .env.example
├── requirements.txt
└── LICENSE
```

## Quick Start
Với mô hình Local Gemma (thông qua LM Studio):

python scripts/run_inference.py --model local-gemma --output data/results/gemma_run0.jsonl
Với các mô hình Cloud (yêu cầu API Key trong .env):

python scripts/run_inference.py --model gpt5 --output data/results/gpt5_run0.jsonl
python scripts/run_inference.py --model gemini --output data/results/gemini_run0.jsonl
python scripts/run_inference.py --model claude --output data/results/claude_run0.jsonl
```bash
pip install -r requirements.txt

# Evaluate reasoning-off results
python scripts/evaluate.py data/results/reasoning_off/ --all

# Compute stability (squared pass rate)
python scripts/compute_stability.py data/results/reasoning_off/
```

## Re-running Inference

```bash
cp .env.example .env
# Edit .env with your API keys

python scripts/run_inference.py --model gpt5 --output results/gpt5.jsonl
python scripts/run_inference.py --model gemini --output results/gemini.jsonl
python scripts/run_inference.py --model claude --output results/claude.jsonl
```

## JSONL Format

Each result file contains one JSON object per line:

```json
{"url": "https://example.com", "response": "{\"is_scam\": true}", "time_taken": 2.5, "label": "phishing"}
```

## License

MIT
// KG
python scripts/run_inference_kg.py --model gemini --output data/results/kg_enhanced/gemini_kg_run0.jsonl

python scripts/run_inference_kg.py --model gpt5 --output data/results/kg_enhanced/gpt5_kg_run0.jsonl
python scripts/run_inference_kg.py --model claude --output data/results/kg_enhanced/claude_kg_run0.jsonl
