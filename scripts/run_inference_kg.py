import os
import sys
import json
import time
import argparse
import warnings
import requests
import concurrent.futures
from pathlib import Path
from bs4 import BeautifulSoup
from tqdm import tqdm
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Import KG Manager
sys.path.append(str(Path(__file__).resolve().parent.parent))
from knowledge_graph.kg_manager import KGManager

from openai import OpenAI
from anthropic import Anthropic
from google import genai
from google.genai import types

API_TIMEOUT = 120
warnings.filterwarnings("ignore", message="Unverified HTTPS request")

SYSTEM_PROMPT = (
    "You are a cybersecurity expert specializing in phishing detection in Vietnam. "
    "You will receive a URL, its HTML code, and additional insights from a Knowledge Graph. "
    "Use all information to determine if the site is a phishing/scam site or safe. "
    'You must respond with ONLY valid JSON: {"is_scam": true} or {"is_scam": false}.'
)

HTML_TRUNCATE_CHARS = 500
FETCH_TIMEOUT = 10
FETCH_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}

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

def build_prompt(url, html_text, kg_context):
    prompt = (
        f"URL: {url}\n"
        f"Knowledge Graph Context: {kg_context}\n"
    )
    if html_text:
        prompt += f"HTML Content: {html_text}\n"
    
    prompt += '\nDetermine if this is a scam. Return ONLY JSON: {"is_scam": true/false}'
    return prompt

# Reuse the same call functions but with new prompts
def call_gpt(client, prompt):
    model = "gpt-5" # Hoặc gpt-4o tùy bạn
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content

def call_claude(client, prompt):
    model = "claude-3-5-sonnet-20240620"
    message = client.messages.create(
        model=model,
        max_tokens=100,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text

def call_gemini(client, prompt):
    model = "gemini-2.5-flash" # Cập nhật theo đúng dashboard của bạn
    # Thêm cơ chế thử lại nếu bị Rate Limit
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=model, 
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
            )
            return response.text
        except Exception as e:
            error_msg = str(e).lower()
            if "429" in error_msg or "quota" in error_msg or "503" in error_msg or "unavailable" in error_msg:
                print(f"\n[Server Busy/Limit] Đang đợi 30s để thử lại lần {attempt+1}...")
                time.sleep(30)
            else:
                raise e
    return json.dumps({"error": "Failed after 3 attempts due to rate limit"})

def call_local_gemma(client, prompt):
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

def run_evaluation(model_name, urls, kg_manager, output_path, resume=True):
    if model_name == "local-gemma":
        client = OpenAI(
            base_url=os.environ.get("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1"),
            api_key="lm-studio"
        )
        call_fn = lambda p: call_local_gemma(client, p)
    elif model_name == "gemini":
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        call_fn = lambda p: call_gemini(client, p)
    elif model_name == "gpt5":
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        call_fn = lambda p: call_gpt(client, p)
    elif model_name == "claude":
        client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        call_fn = lambda p: call_claude(client, p)
    else:
        print(f"Model {model_name} is not yet integrated with KG script.")
        sys.exit(1)

    done_urls = set()
    if resume and output_path and Path(output_path).exists():
        with open(output_path) as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    done_urls.add(obj.get("url", ""))
                except: pass

    remaining = [(u, l) for u, l in urls if (u if u.startswith("http") else f"https://{u}") not in done_urls]
    
    out_f = open(output_path, "a" if resume else "w")
    
    for url, label in tqdm(remaining, desc=f"{model_name} + KG"):
        full_url = url if url.startswith("http") else f"https://{url}"
        html_text = fetch_html(full_url)
        
        # Get Knowledge Graph context
        kg_context = kg_manager.get_context(full_url, html_text)
        
        prompt = build_prompt(full_url, html_text, kg_context)
        
        start = time.time()
        try:
            response = call_fn(prompt)
        except Exception as e:
            response = json.dumps({"error": str(e)})
        elapsed = time.time() - start
        
        result = {
            "url": full_url,
            "response": response,
            "kg_context": kg_context, # Save KG context for debugging
            "time_taken": round(elapsed, 3),
            "label": label,
        }
        
        out_f.write(json.dumps(result) + "\n")
        out_f.flush()

        # Nghỉ 12 giây để không vượt quá 5 RPM (Gói Free)
        if model_name == "gemini":
            time.sleep(12)

    out_f.close()

def main():
    parser = argparse.ArgumentParser(description="Run LLM inference with Knowledge Graph")
    parser.add_argument("--model", choices=["local-gemma", "gemini", "gpt5", "claude"], default="local-gemma", help="Model to use")
    parser.add_argument("--output", required=True, help="Output JSONL file path")
    args = parser.parse_args()

    kg_manager = KGManager()
    base_dir = Path(__file__).resolve().parent.parent
    eval_dir = base_dir / "data" / "evaluation"
    
    urls = load_urls(eval_dir)
    print(f"Loaded {len(urls)} URLs. Starting KG-Enhanced evaluation...")
    
    run_evaluation(args.model, urls, kg_manager, args.output)

if __name__ == "__main__":
    main()
