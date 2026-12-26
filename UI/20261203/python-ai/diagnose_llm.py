"""LLM 連線診斷：在專案根目錄執行  python diagnose_llm.py

不會印出任何 API key 內容，只印第幾把、是否含非 ASCII、耗時。
"""
import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

from core.text_to_gloss import TextToGlossConverter
from core.gemini_models import load_gemma_models, load_models

TEST_TIMEOUT = 60  # 診斷用，故意放寬，才看得出實際要花多久


def collect_raw_keys():
    values = []
    grouped = os.getenv("GEMINI_API_KEYS", "")
    if grouped:
        values += [p.strip() for p in grouped.replace(";", ",").split(",")]
    base = os.getenv("GEMINI_API_KEY", "").strip()
    if base:
        values.append(base)
    indexed = []
    for name, value in os.environ.items():
        if name.startswith("GEMINI_API_KEY_") and name[len("GEMINI_API_KEY_"):].isdigit():
            indexed.append((int(name.rsplit("_", 1)[1]), value))
    values += [v for _, v in sorted(indexed) if v]
    return [v.strip() for v in values if v.strip()]


def post(model, key, payload):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    t0 = time.monotonic()
    try:
        r = requests.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
            json=payload,
            timeout=TEST_TIMEOUT,
        )
        return f"HTTP {r.status_code}, {time.monotonic() - t0:.1f}s"
    except Exception as exc:
        return f"{type(exc).__name__}, {time.monotonic() - t0:.1f}s"


print("=== 1. 金鑰檢查（不顯示內容）===")
keys = collect_raw_keys()
if not keys:
    print("找不到任何 GEMINI_API_KEY*")
for i, k in enumerate(keys, 1):
    bad = [hex(ord(c)) for c in k if ord(c) > 127]
    print(f"  key#{i}: 長度 {len(k)}，", "OK（純 ASCII）" if not bad else f"含非 ASCII 字元 {bad}")
good = [k for k in keys if k.isascii()]

print("\n=== 2. 詞彙表 / prompt 大小 ===")
conv = TextToGlossConverter(
    excel_path="database.xlsx", use_real_api=True, api_keys=good
)
prompt = conv.build_system_prompt()
print(f"  詞彙數量: {len(conv.gloss_vocabulary)}，system prompt 長度: {len(prompt)} 字元")

if not good:
    raise SystemExit("沒有可用的金鑰，請先修好 .env")

key = good[0]
tiny = {"contents": [{"parts": [{"text": "回覆 OK 兩個字"}]}],
        "generationConfig": {"maxOutputTokens": 10}}
full = conv.build_payload("我明天要去醫院")

print("\n=== 3. 各模型耗時（第一把可用金鑰）===")
models = [("gemma", m) for m in load_gemma_models()] + [("gemini", m) for m in load_models()]
for provider, model in models:
    print(f"[{provider}] {model}")
    print("   極短請求 :", post(model, key, tiny))
    print("   完整請求 :", post(model, key, full))
