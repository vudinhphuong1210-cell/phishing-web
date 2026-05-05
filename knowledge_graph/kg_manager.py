import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

class KGManager:
    def __init__(self, kg_dir=None):
        if kg_dir is None:
            self.kg_dir = Path(__file__).resolve().parent / "data"
        else:
            self.kg_dir = Path(kg_dir)
            
        self.layers = {
            "brands": self._load_layer("layer1_brands.json"),
            "patterns": self._load_layer("layer2_patterns.json"),
            "infra": self._load_layer("layer3_infrastructure.json"),
            "context": self._load_layer("layer4_context.json")
        }

    def _load_layer(self, filename):
        path = self.kg_dir / filename
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return []

    def _check_decay(self, timestamp_str):
        """Implement the 90-day decay rule: Triples older than 90 days are discounted by 50%."""
        if not timestamp_str:
            return 1.0
        try:
            ts = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
            age = datetime.now() - ts
            if age.days > 90:
                return 0.5
        except:
            pass
        return 1.0

    def get_context(self, url, html_text=""):
        context_parts = []
        
        # 1. Match Brand (Layer 1)
        matched_brand = None
        for brand in self.layers["brands"]:
            # Check root domains
            for domain in brand["verified_root_domains"]:
                if domain in url:
                    matched_brand = brand
                    context_parts.append(f"[KG Layer 1] Đây là website CHÍNH THỨC của {brand['official_name_vi']}.")
                    break
            
            # Check typosquatting variants
            if not matched_brand:
                for variant in brand["typosquatting_variants"]:
                    if variant in url:
                        matched_brand = brand
                        context_parts.append(f"[KG Layer 1] CẢNH BÁO: URL này khớp với một biến thể giả mạo đã biết của {brand['official_name_vi']}.")
                        break
        
        # 2. Match Patterns (Layer 2)
        if html_text:
            for pattern in self.layers["patterns"]:
                match_count = 0
                for phrase in pattern["social_engineering_phrases"]:
                    if phrase.lower() in html_text.lower():
                        match_count += 1
                
                if match_count >= 2: # At least 2 phrases match
                    context_parts.append(f"[KG Layer 2] Phát hiện mẫu tấn công lừa đảo: {pattern['id']}. Có các cụm từ đe dọa/dụ dỗ đặc trưng.")
        
        # 3. Match Infrastructure (Layer 3)
        try:
            domain = urlparse(url).netloc
            current_ip = socket.gethostbyname(domain)
            for infra in self.layers["infra"]:
                if infra["ip_address"] == current_ip:
                    context_parts.append(f"[KG Layer 3] CẢNH BÁO HẠ TẦNG: Domain này dùng chung IP ({current_ip}) với các chiến dịch lừa đảo trước đây tại {infra.get('hosting_provider', 'không rõ')}.")
                    break
        except:
            pass
        
        # 4. Temporal Context (Layer 4)
        current_date = datetime.now()
        for event in self.layers["context"]:
            start_date = datetime.fromisoformat(event["date_range"][0])
            end_date = datetime.fromisoformat(event["date_range"][1])
            if start_date <= current_date <= end_date:
                context_parts.append(f"[KG Layer 4] Ngữ cảnh thời gian: Hiện đang trong {event['name']}. {event['description']}")

        return "\n".join(context_parts) if context_parts else "Không tìm thấy thông tin bổ trợ trong Knowledge Graph."

if __name__ == "__main__":
    # Test
    kg = KGManager()
    test_url = "vietcombank-secure.com/login"
    test_html = "Tài khoản của bạn đã bị tạm khóa. Vui lòng xác minh ngay."
    print(f"Testing URL: {test_url}")
    print(kg.get_context(test_url, test_html))
