import json
import socket
import requests
import time
from pathlib import Path
from urllib.parse import urlparse
from tqdm import tqdm

def get_domain(url):
    if not url.startswith("http"):
        url = "http://" + url
    return urlparse(url).netloc

def get_infra_info(domain):
    try:
        ip = socket.gethostbyname(domain)
        # Use ip-api.com (free for non-commercial, no key needed)
        resp = requests.get(f"http://ip-api.com/json/{ip}", timeout=5).json()
        if resp["status"] == "success":
            return {
                "id": f"infra_ip_{ip.replace('.', '_')}",
                "ip_address": ip,
                "asn": resp.get("as", "Unknown"),
                "hosting_provider": resp.get("isp", "Unknown"),
                "country": resp.get("country", "Unknown"),
                "city": resp.get("city", "Unknown")
            }
    except:
        pass
    return None

def main():
    base_dir = Path(__file__).resolve().parent.parent
    blacklist_path = base_dir / "data" / "evaluation" / "eval_blacklist.txt"
    output_path = base_dir / "knowledge_graph" / "data" / "layer3_infrastructure.json"

    if not blacklist_path.exists():
        print("Error: eval_blacklist.txt not found.")
        return

    with open(blacklist_path) as f:
        urls = [line.strip() for line in f if line.strip()]

    print(f"Scanning infrastructure for {len(urls)} domains (Sample first 50 to avoid rate limits)...")
    
    infra_data = []
    seen_ips = set()
    
    # Scanning first 50 for demo (you can increase this)
    for url in tqdm(urls[:50]):
        domain = get_domain(url)
        info = get_infra_info(domain)
        if info and info["ip_address"] not in seen_ips:
            infra_data.append(info)
            seen_ips.add(info["ip_address"])
        time.sleep(1) # Be nice to the API

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(infra_data, f, indent=2, ensure_ascii=False)

    print(f"Success! Saved {len(infra_data)} infrastructure nodes to {output_path}")

if __name__ == "__main__":
    main()
