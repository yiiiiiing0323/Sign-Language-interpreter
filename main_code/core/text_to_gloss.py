"""Text-to-Gloss conversion for the second-stage input path.

This module is intentionally independent from the camera A/B pipeline.  It
uses the project's Excel ``中文`` column as a first-pass Gloss allow-list and
asks a configured LLM provider for a structured conversion from ordinary
Traditional Chinese to the project's Gloss order.

The model is not allowed to invent an animation vocabulary.  The returned
Gloss sequence is validated locally before it is exposed to the caller.
"""

import json
import logging
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import pandas as pd
try:
    import requests
except ImportError:  # pragma: no cover - production requirements include requests
    requests = None
try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - requirements.txt includes python-dotenv
    load_dotenv = None

from core.word_normalization import word_alternatives
from core.gemini_models import (
    DEFAULT_MODELS,
    GEMINI_MAX_ATTEMPTS,
    GEMINI_RETRY_BACKOFF_SECONDS,
    GEMINI_RETRY_STATUS_CODES,
    MODEL_REQUEST_TIMEOUT,
    TOTAL_REQUEST_TIMEOUT,
    configure_model_thinking,
    load_gemma_models,
    load_models,
)
from core.llm_providers import load_provider_order
from core.cgu_gateway import (
    CGU_REQUEST_TIMEOUT,
    CGUGatewayError,
    generate_json as cgu_generate_json,
    load_cgu_api_key,
    load_cgu_models,
)


logger = logging.getLogger(__name__)

if load_dotenv is not None:
    # Keep standalone use of this module consistent with main.py.  Existing
    # environment variables still win by python-dotenv's default behavior.
    load_dotenv()


# These are semantic markers produced by the text converter.  They describe
# grammar/non-manual information and therefore do not have to be rows in the
# camera-rule Excel sheet.
DEFAULT_SYSTEM_MARKERS = {
    "Q_YN",
    "Q_WH",
    "ASPECT_COMPLETE",
    "ASPECT_EXPERIENCE",
    "ASPECT_PROGRESSIVE",
    "ASPECT_CONTINUOUS",
    "NEG_NOT",
    "NEG_NONE",
    "NEG_DONT",
    "NEG_CANNOT",
    "完成",
    "進行",
    "持續",
    "過",
    "不",
    "沒有",
    "不要",
    "不能",
}


class TextToGlossError(RuntimeError):
    """Raised when no model/key attempt can produce a valid response."""


class TextToGlossConverter:
    """Convert ordinary Traditional Chinese into a validated Gloss sequence.

    The converter deliberately keeps the API call and local validation in one
    small module so that ``main.py`` can later connect a text box or a speech
    recognizer without changing the existing A/B camera pipeline.
    """

    def __init__(
        self,
        excel_path: str = "database.xlsx",
        sheet_name: str = "工作表3",
        chinese_column: str = "中文",
        api_keys: Optional[Sequence[str]] = None,
        models: Optional[Sequence[str]] = None,
        timeout: float = 15.0,
        use_real_api: bool = True,
        session: Optional[Any] = None,
    ):
        self.excel_path = excel_path
        self.sheet_name = sheet_name
        self.chinese_column = chinese_column
        self.timeout = timeout
        self.use_real_api = use_real_api
        self.models = tuple(models or self.load_models())
        self.session = session or (requests.Session() if requests is not None else None)
        self.system_markers = set(DEFAULT_SYSTEM_MARKERS)
        self.gloss_vocabulary = self.load_gloss_vocabulary(
            excel_path,
            sheet_name=sheet_name,
            chinese_column=chinese_column,
        )
        self.allowed_glosses = self.gloss_vocabulary | self.system_markers
        self.api_keys = self._dedupe(api_keys if api_keys is not None else self.load_api_keys())

    @staticmethod
    def _dedupe(values: Iterable[str]) -> List[str]:
        result = []
        seen = set()
        for value in values:
            text = str(value).strip()
            if text and text not in seen:
                result.append(text)
                seen.add(text)
        return result

    @classmethod
    def load_api_keys(cls) -> List[str]:
        """Load keys in deterministic rotation order without logging values.

        Supported .env names:
        - GEMINI_API_KEY (the existing project setting)
        - GEMINI_API_KEY_1, GEMINI_API_KEY_2, ...
        - GEMINI_API_KEYS=key_a,key_b,key_c
        """
        values = []
        grouped = os.getenv("GEMINI_API_KEYS", "")
        if grouped:
            values.extend(part.strip() for part in grouped.replace(";", ",").split(","))

        base = os.getenv("GEMINI_API_KEY", "").strip()
        if base:
            values.append(base)

        indexed = []
        for name, value in os.environ.items():
            if name.startswith("GEMINI_API_KEY_") and name[len("GEMINI_API_KEY_"):].isdigit():
                indexed.append((int(name.rsplit("_", 1)[1]), value))
        values.extend(value for _, value in sorted(indexed) if value)
        return cls._dedupe(values)

    @classmethod
    def load_models(cls) -> List[str]:
        """Load an optional comma-separated model fallback list from .env."""
        return load_models()

    @staticmethod
    def _find_column(columns: Iterable[Any], preferred: str) -> Optional[Any]:
        columns = list(columns)
        if preferred in columns:
            return preferred
        preferred_text = str(preferred).strip()
        for column in columns:
            if str(column).strip() == preferred_text:
                return column
        return None

    @classmethod
    def load_gloss_vocabulary(
        cls,
        excel_path: str,
        sheet_name: str = "工作表3",
        chinese_column: str = "中文",
    ) -> Set[str]:
        """Read standard words and alternatives from the Excel 中文 column.

        Values such as ``我_A`` and ``爸爸/父親`` are normalized into usable
        alternatives. Blank rows, IDs, and rule expressions are ignored.
        """
        try:
            frame = pd.read_excel(excel_path, sheet_name=sheet_name)
        except Exception as exc:
            raise TextToGlossError(f"無法讀取 Gloss 詞彙來源：{excel_path}: {exc}") from exc

        column = cls._find_column(frame.columns, chinese_column)
        if column is None:
            raise TextToGlossError(
                f"Excel 工作表 {sheet_name!r} 找不到詞彙欄位 {chinese_column!r}；"
                f"目前欄位為 {list(frame.columns)!r}"
            )

        vocabulary: Set[str] = set()
        for value in frame[column].tolist():
            if value is None or pd.isna(value):
                continue
            text = str(value).strip()
            if not text or text.lower() == "nan":
                continue
            for alternative in word_alternatives(text, strip_suffix=True):
                if alternative:
                    vocabulary.add(alternative)
        return vocabulary

    @property
    def supported_glosses(self) -> List[str]:
        return sorted(self.gloss_vocabulary)

    def build_system_prompt(self) -> str:
        vocabulary = "、".join(self.supported_glosses)
        return f"""你是本專題的台灣手語 Gloss 語序轉換器。

請把輸入的繁體中文句子轉換成第一版專題規格使用的台灣手語 Gloss 順序。
這個功能只負責「一般中文 → Gloss」，不負責 Blender 動畫播放，也不負責補寫背景故事。

【工作流程】
請在心中依序完成以下四步，但輸出時不要說明分析過程：
1. 擷取句子中明確出現的語意：時間、情境、地點、主題、主詞、受詞、動詞、體貌、否定、疑問。
2. 將每個語意對應到下方的單一專案 Gloss。只能使用完全相同的詞彙；不要把一個詞拆成多個詞，也不要自行創造同義詞。
3. 依語意角色排列 Gloss，不要照中文逐字翻譯；最後再檢查每個輸入語意是否只出現一次。
4. 檢查輸出是否保留原句的語意、否定、體貌與疑問類型；沒有明確出現的資訊不可新增。

【語序規則】
1. 預設順序為：[時間/情境] → [地點] → [主題] → [主詞] → [受詞] → [動詞] → [體貌/否定] → [疑問標記]。
2. 只有原句明確提供的角色才能放入結果；不存在的角色留空，不可為了讓句子完整而補人、補地點、補時間或補動作。
3. 若句子是「主題，評論」結構，主題放在評論前；不要把主題重複當成主詞或受詞。
4. 時間、地點通常前置，但若原句沒有時間或地點就不要新增任何時間、地點 Gloss。
5. 「不、沒有、不要、不能、已經、過、正在、完成」等語意不可刪除、弱化或互相替換。只在原句明確表達時加入對應標記。
6. 是非問句使用 Q_YN；含「誰、什麼、哪裡、哪個、幾、怎麼、為什麼」等疑問詞的問句使用 Q_WH。疑問詞本身也要保留。
7. 「sentence」是給畫面顯示的自然中文；它的中文語序不可反過來覆蓋「gloss_sequence」的手語語序。

【禁止事項】
1. 不可逐字照抄中文語序，也不可只依標點決定 Gloss 順序。
2. 不可加入原句沒有的事件、人物、日期、數字、地點、身分或情緒。
3. 不可輸出候選詞、斜線、括號、Markdown、解釋或分析文字。
4. 不可把自然中文中為了通順而補出的「是、會、了」等字，當成一定要加入的 Gloss；只有原句語意明確且詞彙表有對應時才加入。
5. 一個中文概念只能選一個 Gloss。若有多個可能詞，依整句語意選最符合的一個，不要同時輸出多個候選。

【判斷範例】
以下只示範語意排列方式；實際輸出仍必須受專案 Gloss 詞彙表限制：
- 「我明天去醫院。」→ ["明天", "醫院", "我", "去"]
- 「誰昨天去學校？」→ ["昨天", "學校", "誰", "去", "Q_WH"]
- 「你吃過飯嗎？」→ ["你", "飯", "吃", "ASPECT_EXPERIENCE", "Q_YN"]
- 「我沒有去學校。」→ ["我", "學校", "去", "NEG_NONE"]

【詞彙與未知詞】
只能使用下方的專案 Gloss 詞彙或系統保留標記。
若輸入語意沒有對應詞，將原本無法對應的詞放入 unsupported_words；不要默默替換成近義詞，也不要為了填滿 gloss_sequence 而猜測。

【專案目前可用 Gloss 詞彙】
{vocabulary}

【系統保留標記】
Q_YN、Q_WH、ASPECT_COMPLETE、ASPECT_EXPERIENCE、ASPECT_PROGRESSIVE、
ASPECT_CONTINUOUS、NEG_NOT、NEG_NONE、NEG_DONT、NEG_CANNOT、完成、進行、持續、過、
不、沒有、不要、不能

【輸出格式】
只能回傳 JSON，不要使用 Markdown code block：
{{
  "input_sentence": "原始輸入句子",
  "gloss_sequence": ["Gloss1", "Gloss2"],
  "gloss_text": "Gloss1 Gloss2",
  "sentence": "自然中文句子",
  "unsupported_words": []
}}
"""

    def build_payload(self, sentence: str) -> Dict[str, Any]:
        return {
            "systemInstruction": {"parts": [{"text": self.build_system_prompt()}]},
            "contents": [
                {
                    "parts": [
                        {
                            "text": (
                                "請依照規則轉換以下一般中文句子，不要回傳額外說明：\n"
                                f"{sentence.strip()}"
                            )
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 300,
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {
                        "input_sentence": {"type": "STRING"},
                        "gloss_sequence": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "gloss_text": {"type": "STRING"},
                        "sentence": {"type": "STRING"},
                        "unsupported_words": {"type": "ARRAY", "items": {"type": "STRING"}},
                    },
                    "required": [
                        "input_sentence",
                        "gloss_sequence",
                        "gloss_text",
                        "sentence",
                        "unsupported_words",
                    ],
                },
            },
        }

    def validate_result(self, payload: Dict[str, Any], input_sentence: str) -> Dict[str, Any]:
        """Validate and normalize an LLM response against the Excel allow-list."""
        if not isinstance(payload, dict):
            raise TextToGlossError("Text-to-Gloss 回應不是 JSON 物件")

        raw_sequence = payload.get("gloss_sequence", [])
        if not isinstance(raw_sequence, list):
            raise TextToGlossError("gloss_sequence 必須是陣列")

        accepted: List[str] = []
        unsupported: List[str] = []
        for raw_token in raw_sequence:
            token = str(raw_token).strip()
            if not token:
                continue
            if token in self.allowed_glosses:
                accepted.append(token)
            else:
                unsupported.append(token)

        given_unsupported = payload.get("unsupported_words", [])
        if isinstance(given_unsupported, list):
            unsupported.extend(str(word).strip() for word in given_unsupported if str(word).strip())

        # Preserve order while removing duplicate error reports.
        unsupported = list(dict.fromkeys(unsupported))
        if not accepted and not unsupported:
            raise TextToGlossError("LLM 沒有產生任何 Gloss 或未支援詞")

        sentence = str(payload.get("sentence", "")).strip()
        if not sentence:
            sentence = input_sentence.strip()

        return {
            "input_sentence": str(payload.get("input_sentence") or input_sentence).strip(),
            "gloss_sequence": accepted,
            "gloss_text": " ".join(accepted),
            "sentence": sentence,
            "unsupported_words": unsupported,
            "validated": True,
        }

    def convert(self, sentence: str) -> Dict[str, Any]:
        """Call configured LLM providers and return a validated Gloss result."""
        sentence = str(sentence or "").strip()
        if not sentence:
            raise ValueError("輸入句子不可為空")
        if not self.use_real_api:
            raise TextToGlossError("目前設定為離線模式，未執行 LLM API")
        cgu_api_key = load_cgu_api_key()
        if not self.api_keys and not cgu_api_key:
            raise TextToGlossError(
                "找不到 CGU_API_KEY 或 GEMINI_API_KEY"
            )
        if self.session is None:
            raise TextToGlossError("目前 Python 環境沒有安裝 requests，請先安裝 requirements.txt")

        errors = []
        payload = self.build_payload(sentence)
        request_deadline = time.monotonic() + TOTAL_REQUEST_TIMEOUT
        cgu_schema = {
            "type": "object",
            "properties": {
                "input_sentence": {"type": "string"},
                "gloss_sequence": {"type": "array", "items": {"type": "string"}},
                "gloss_text": {"type": "string"},
                "sentence": {"type": "string"},
                "unsupported_words": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "input_sentence",
                "gloss_sequence",
                "gloss_text",
                "sentence",
                "unsupported_words",
            ],
            "additionalProperties": False,
        }

        for provider in load_provider_order():
            remaining_time = request_deadline - time.monotonic()
            if remaining_time <= 0:
                errors.append("已達 LLM provider 備援總等待上限")
                break

            if provider == "gemma":
                # gemma-4-26b-a4b-it is the school-hosted Gemma model. Route
                # it through MercuryAPI so this path does not use Google quota.
                if not cgu_api_key:
                    continue
                user_input = payload["contents"][0]["parts"][0]["text"]
                for model in load_gemma_models():
                    remaining_time = request_deadline - time.monotonic()
                    if remaining_time <= 0:
                        errors.append("已達 Gemma Gateway 備援總等待上限")
                        break
                    try:
                        parsed = cgu_generate_json(
                            api_key=cgu_api_key,
                            model=model,
                            instructions=payload["systemInstruction"]["parts"][0]["text"],
                            input_text=user_input,
                            schema_name="traditional_chinese_to_sign_gloss",
                            schema=cgu_schema,
                            timeout=min(self.timeout, CGU_REQUEST_TIMEOUT, remaining_time),
                            session=self.session,
                            max_output_tokens=300,
                        )
                        result = self.validate_result(parsed, sentence)
                        logger.info(
                            "text_to_gloss_success provider=%s model=%s gloss_count=%s unsupported=%s",
                            provider,
                            model,
                            len(result["gloss_sequence"]),
                            len(result["unsupported_words"]),
                        )
                        return result
                    except Exception as exc:
                        errors.append(f"{provider}/{model}: {exc}")
                        continue

            if provider == "cgu":
                if not cgu_api_key:
                    continue
                user_input = payload["contents"][0]["parts"][0]["text"]
                for model in load_cgu_models():
                    remaining_time = request_deadline - time.monotonic()
                    if remaining_time <= 0:
                        errors.append("已達 CGU Gateway 備援總等待上限")
                        break
                    try:
                        parsed = cgu_generate_json(
                            api_key=cgu_api_key,
                            model=model,
                            instructions=payload["systemInstruction"]["parts"][0]["text"],
                            input_text=user_input,
                            schema_name="traditional_chinese_to_sign_gloss",
                            schema=cgu_schema,
                            timeout=min(self.timeout, CGU_REQUEST_TIMEOUT, remaining_time),
                            session=self.session,
                            max_output_tokens=300,
                        )
                        result = self.validate_result(parsed, sentence)
                        logger.info(
                            "text_to_gloss_success provider=%s model=%s gloss_count=%s unsupported=%s",
                            provider,
                            model,
                            len(result["gloss_sequence"]),
                            len(result["unsupported_words"]),
                        )
                        return result
                    except Exception as exc:
                        errors.append(f"{provider}/{model}: {exc}")
                        continue

            if provider == "gemini":
                current_models = self.models
                for key_index, api_key in enumerate(self.api_keys, start=1):
                    for model in current_models:
                        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                        for attempt in range(1, GEMINI_MAX_ATTEMPTS + 1):
                            remaining_time = request_deadline - time.monotonic()
                            if remaining_time <= 0:
                                errors.append("已達 Gemini 備援翻譯總等待上限")
                                break
                            try:
                                configure_model_thinking(payload, model)
                                response = self.session.post(
                                    url,
                                    headers={
                                        "Content-Type": "application/json",
                                        "x-goog-api-key": api_key,
                                    },
                                    json=payload,
                                    timeout=min(
                                        self.timeout,
                                        MODEL_REQUEST_TIMEOUT,
                                        remaining_time,
                                    ),
                                )
                                if response.status_code != 200:
                                    errors.append(f"{provider} key#{key_index}/{model}: HTTP {response.status_code}")
                                    if response.status_code in GEMINI_RETRY_STATUS_CODES and attempt < GEMINI_MAX_ATTEMPTS:
                                        time.sleep(min(GEMINI_RETRY_BACKOFF_SECONDS * attempt, max(0.0, request_deadline - time.monotonic())))
                                        continue
                                    break

                                data = response.json()
                                raw_text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                                parsed = json.loads(raw_text)
                                result = self.validate_result(parsed, sentence)
                                logger.info(
                                    "text_to_gloss_success provider=%s key_index=%s model=%s gloss_count=%s unsupported=%s",
                                    provider,
                                    key_index,
                                    model,
                                    len(result["gloss_sequence"]),
                                    len(result["unsupported_words"]),
                                )
                                return result
                            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                                errors.append(f"{provider} key#{key_index}/{model}: {type(exc).__name__}")
                                if attempt < GEMINI_MAX_ATTEMPTS and time.monotonic() < request_deadline:
                                    time.sleep(min(GEMINI_RETRY_BACKOFF_SECONDS * attempt, max(0.0, request_deadline - time.monotonic())))
                                    continue
                                break
                            except Exception as exc:
                                errors.append(f"{provider} key#{key_index}/{model}: {type(exc).__name__}")
                                break

        raise TextToGlossError("所有 Text-to-Gloss provider 嘗試皆失敗：" + "; ".join(errors))


__all__ = [
    "DEFAULT_MODELS",
    "DEFAULT_SYSTEM_MARKERS",
    "TextToGlossConverter",
    "TextToGlossError",
]
