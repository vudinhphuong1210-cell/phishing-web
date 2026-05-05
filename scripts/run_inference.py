import os
import sys
import json
import time
import hashlib
import argparse
import warnings
import requests
import signal
from pathlib import Path
from bs4 import BeautifulSoup
from tqdm import tqdm

import concurrent.futures
from openai import OpenAI
from anthropic import Anthropic
from google import genai
from google.genai import types

API_TIMEOUT = 120




warnings.filterwarnings("ignore", message="Unverified HTTPS request")

SYSTEM_PROMPT = (
    "You are a cybersecurity expert specializing in phishing detection. "
    "You will receive a URL and its HTML code. Analyze both to determine if the site is safe or not. "
    'You must respond with ONLY valid JSON in this exact format: {"is_scam": true} or {"is_scam": false}. '
    "No other text, no explanations, no markdown. Just the raw JSON object."
)

HTML_TRUNCATE_CHARS = 500
FETCH_TIMEOUT = 10
FETCH_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}


def url_to_filename(url):
    h = hashlib.md5(url.encode()).hexdigest()[:12]
    safe = url.replace("https://", "").replace("http://", "").replace("/", "_").replace(":", "_")
    safe = safe[:80]
    return f"{safe}_{h}.html"


def html_content(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    data = soup.get_text(separator=" ", strip=True)
    return data if len(data) <= HTML_TRUNCATE_CHARS else data[:HTML_TRUNCATE_CHARS] + "\n... (truncated)"


def fetch_html(url):
    try:
        resp = requests.get(url, headers=FETCH_HEADERS, timeout=FETCH_TIMEOUT, verify=False)
        resp.encoding = resp.apparent_encoding or "utf-8"
        return html_content(resp.text)
    except Exception:
        return None


def build_prompt(url, html_text=None):
    prompt = (
        "You will receive a URL and its HTML code. Analyze both to determine if the site is safe or not. "
        'Return ONLY JSON: {"is_scam": true/false} '
        f"URL: {url}"
    )
    if html_text:
        prompt += f" HTML Content: {html_text}"
    return prompt


def call_gpt(client, prompt, reasoning=False):
    model = "gpt-5"
    effort = "high" if reasoning else "minimal"
    response = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=prompt,
        reasoning={"effort": effort},
        max_output_tokens=500,
    )
    return response.output_text


def call_gemini(client, prompt, reasoning=False):
    model = "gemini-2.5-pro"
    thinking_budget = 8192 if reasoning else 128
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
    )
    response = client.models.generate_content(model=model, contents=prompt, config=cfg)
    return response.text


def call_claude(client, prompt, reasoning=False):
    model = "claude-sonnet-4-20250514"
    kwargs = {
        "model": model,
        "max_tokens": 100,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": prompt}],
    }
    if reasoning:
        kwargs["temperature"] = 1
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": 1024}
        kwargs["max_tokens"] = 1124
    message = client.messages.create(**kwargs)
    for block in message.content:
        if block.type == "text":
            return block.text
    return ""


def call_local_gemma(client, prompt, reasoning=False):
    model = os.environ.get("LOCAL_GEMMA_MODEL", "google/gemma-4-e4b")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0,
        max_tokens=500,
    )
    return response.choices[0].message.content


def load_urls(eval_dir):
    urls = []
    for fname, label in [("eval_blacklist.txt", "phishing"), ("eval_whitelist.txt", "legitimate")]:
        path = Path(eval_dir) / fname
        with open(path) as f:
            for line in f:
                url = line.strip()
                if url:
                    urls.append((url, label))
    return urls


def run_evaluation(model_name, urls, reasoning=False, html_dir=None, output_path=None, resume=True):
    if model_name.startswith("gpt"):
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        call_fn = lambda p: call_gpt(client, p, reasoning)
    elif model_name.startswith("gemini"):
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        call_fn = lambda p: call_gemini(client, p, reasoning)
    elif model_name.startswith("claude"):
        client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        call_fn = lambda p: call_claude(client, p, reasoning)
    elif model_name == "local-gemma":
        client = OpenAI(
            base_url=os.environ.get("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
            api_key="lm-studio"
        )
        call_fn = lambda p: call_local_gemma(client, p, reasoning)
    else:
        print(f"Unknown model: {model_name}")
        sys.exit(1)

    done_urls = set()
    existing_results = []
    if resume and output_path and Path(output_path).exists():
        with open(output_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    done_urls.add(obj.get("url", ""))
                    existing_results.append(line)
                except json.JSONDecodeError:
                    pass
        print(f"Resuming: {len(done_urls)} URLs already done")

    remaining = [(u, l) for u, l in urls if (u if u.startswith("http") else f"https://{u}") not in done_urls]
    print(f"Remaining: {len(remaining)} URLs")

    mode = "a" if existing_results else "w"
    out_f = open(output_path, mode) if output_path else None

    for url, label in tqdm(remaining, desc=f"{model_name} ({'reasoning' if reasoning else 'no-reasoning'})"):
        full_url = url if url.startswith("http") else f"https://{url}"

        html_text = None
        if html_dir:
            html_path = Path(html_dir) / url_to_filename(url)
            if html_path.exists():
                with open(html_path, encoding="utf-8") as f:
                    html_text = html_content(f.read())
        
        if html_text is None:
            html_text = fetch_html(full_url)

        prompt = build_prompt(full_url, html_text)
        
        start = time.time()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(call_fn, prompt)
                response = future.result(timeout=API_TIMEOUT)
        except concurrent.futures.TimeoutError:
            response = json.dumps({"error": "API call timed out after 120s"})
        except Exception as e:
            response = json.dumps({"error": str(e)})
        elapsed = time.time() - start
        
        result = {
            "url": full_url,
            "response": response,
            "time_taken": round(elapsed, 3),
            "label": label,
        }
        
        if out_f:
            out_f.write(json.dumps(result) + "\n")
            out_f.flush()

    if out_f:
        out_f.close()
        print(f"Results written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Run LLM inference for phishing detection")
    parser.add_argument("--model", required=True, choices=["gpt5", "gemini", "claude", "local-gemma"], help="Model to use")
    parser.add_argument("--reasoning", action="store_true", help="Enable reasoning/thinking mode")
    parser.add_argument("--eval-dir", default=None, help="Directory with eval_blacklist.txt and eval_whitelist.txt")
    parser.add_argument("--html-dir", default=None, help="Directory with pre-crawled HTML files (if omitted, fetches live)")
    parser.add_argument("--output", required=True, help="Output JSONL file path")
    parser.add_argument("--no-resume", action="store_true", help="Start from scratch instead of resuming")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    eval_dir = args.eval_dir or str(base_dir / "data" / "evaluation")

    urls = load_urls(eval_dir)
    print(f"Loaded {len(urls)} URLs for evaluation")
    print(f"Mode: reasoning {'ON' if args.reasoning else 'OFF'}")

    run_evaluation(args.model, urls, reasoning=args.reasoning, html_dir=args.html_dir,
                   output_path=args.output, resume=not args.no_resume)


if __name__ == "__main__":
    main()
