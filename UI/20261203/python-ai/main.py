# -*- coding: utf-8 -*-
import sys
sys.dont_write_bytecode = True

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

print("[追蹤雷達] 1. 成功讀取檔案，開始執行...")

import cv2
import numpy as np
import time
import traceback
import pandas as pd
from PIL import Image, ImageDraw, ImageFont 
import threading  
import requests   
import os
import hashlib
from dotenv import load_dotenv
from flask import Flask, request, jsonify, Response
from flask_cors import CORS

from core.feature_registry import AI_TENSOR_DIM, AI_TENSOR_LAYOUT_VERSION
from core.logging_config import get_logger, setup_logging
from core.word_normalization import normalize_output_word

# ========================================
# ⭐ 新增：PyTorch 與融合模組
# ========================================
import torch
import torch.nn as nn
import json
from collections import deque

print("[追蹤雷達] 2. 成功載入基礎套件...")
import mediapipe as mp

# 載入獨立出來的 A 流與 B 流
from a_stream import AStreamFeatureExtractor
try:
    from b_stream import BStreamGestureMatcher
    print("[追蹤雷達] 4. 成功找到 a_stream 與 b_stream 模組...")
except ImportError:
    print("⚠️ 找不到 b_stream.py，程式可能無法完整運作。")

# ⭐ 新增：匯入融合模組
from fusion import DecisionFusion
from compound_phrase import CompoundPhraseResolver
from core.gloss_history import AppendOnlyGlossHistory
from core.facial_expression import FacialExpressionTracker
from core.gemini_models import (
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
from core.text_to_gloss import TextToGlossConverter, TextToGlossError

logger = get_logger(__name__)
perf_logger = get_logger("performance")
# Match main_old.py: make provider credentials available as soon as the
# entry-point module is imported, including when Flask initializes first.
load_dotenv()

# Flask/Web 前端共享狀態。這些是從 main.py 搬入的網頁串流與輪詢介面所需狀態。
app = Flask(__name__)
import logging
logging.getLogger("werkzeug").setLevel(logging.ERROR)
CORS(app)

latest_frame = None
latest_recognized_word = ""
latest_recognized_words = []
recognized_words_lock = threading.Lock()
latest_llm_sentence = ""
llm_status = "idle"
frame_lock = threading.Lock()
is_recognition_active = False
is_camera_active = False

def resource_path(relative_path):
    """
    回傳專案資源檔的實際路徑。

    為什麼需要這個函式：
    1. 直接用 python main.py 執行時，資料檔通常在專案資料夾。
    2. 用 PyInstaller 打包成 exe 後，資料檔會被複製到 exe 的暫存/輸出資料夾。
    3. 如果程式仍然只寫 open("label_map.json")，exe 很容易因工作目錄不同而找不到檔案。

    這個函式會優先找 PyInstaller 的資源資料夾，再找目前工作目錄，
    讓同一份程式碼可以同時支援開發模式與可執行檔模式。
    """
    base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    packaged_path = os.path.join(base_path, relative_path)
    if os.path.exists(packaged_path):
        return packaged_path
    return os.path.join(os.getcwd(), relative_path)


def open_camera(camera_indices=(0, 1, 2, 3), width=640, height=480):
    """
    嘗試開啟可用攝影機。

    原本程式只嘗試 camera index 0：
        cv2.VideoCapture(0, cv2.CAP_DSHOW)

    但 Windows 筆電常見狀況包括：
    - 內建鏡頭不是 index 0
    - 其他程式正在占用 index 0
    - CAP_DSHOW 在某些攝影機驅動上失敗，但一般 backend 可用
    - exe 模式下工作目錄不同，使用者只看到程式沒開鏡頭，log 又沒有說明

    因此這裡會依序嘗試多個 index 與 backend。
    每次成功/失敗都寫入 system.log，方便判斷問題是攝影機權限、index 錯誤，
    還是 OpenCV backend 不相容。
    """
    backends = [
        ("CAP_DSHOW", cv2.CAP_DSHOW),
        ("DEFAULT", 0),
    ]

    for index in camera_indices:
        for backend_name, backend in backends:
            logger.info("嘗試開啟攝影機 index=%s backend=%s", index, backend_name)
            cap = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
            if not cap.isOpened():
                cap.release()
                logger.warning("攝影機開啟失敗 index=%s backend=%s", index, backend_name)
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

            # 讀一幀確認不是「裝置 opened 但實際無畫面」。
            ok, frame = cap.read()
            if ok and frame is not None:
                logger.info("攝影機開啟成功 index=%s backend=%s", index, backend_name)
                return cap, index, backend_name

            cap.release()
            logger.warning("攝影機可開啟但讀不到畫面 index=%s backend=%s", index, backend_name)

    return None, None, None

# ========================================
# ⭐ 新增：LSTM 模型定義
# ========================================
class SignRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes):
        super().__init__()
        self.rnn = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])

# 中文字體繪製器（保持不變）
def put_chinese_text(img, text, position, text_color=(0, 255, 0), font_size=40):
    try:
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        try:
            font = ImageFont.truetype("msjh.ttc", font_size)
        except IOError:
            font = ImageFont.load_default() 
            
        draw.text(position, text, font=font, fill=text_color)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    except Exception as e:
        cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 1.5, text_color, 3)
        return img

# ==========================================
# 🌟 LLM 翻譯模組（保持你原有的 Gemini 版本）
# ==========================================
class TranslationWorker:
    def __init__(
        self,
        api_key,
        use_real_api=False,
        text_to_gloss_converter=None,
        history_writer=None,
        candidate_merger=None,
    ):
        self.use_real_api = use_real_api
        self.api_key = api_key
        self.text_to_gloss_converter = text_to_gloss_converter
        self.history_writer = history_writer
        self.candidate_merger = candidate_merger
        self.word_buffer = []
        # 跟 word_buffer 一一對應，但保留 _A/_B/_N/_S 尾碼，只給複合詞比對用。
        # word_buffer 本身維持乾淨（顯示、送 Gemini 用），不受這個影響。
        self.raw_word_buffer = []
        self.final_sentence = ""
        # 第一階段可提供 UI 選擇的自然中文候選句。最多保留兩句；
        # final_sentence 維持第一候選，讓既有畫面與流程相容。
        self.sentence_candidates = []
        self.selected_sentence_index = None
        self._sentence_candidates_lock = threading.Lock()
        self.is_translating = False
        self.last_word_time = time.time()
        self.last_added_word = ""  
        self.last_hands_seen_time = time.time()

        self.debounce_time = 2.0     
        self.translate_delay = 2.0
        self.display_duration = 5.0  
        self.translation_done_time = 0 

        # 保留辨識批次的原始/正規化 Gloss，供第二階段比對與失敗備援。
        self.last_camera_gloss_sequence = []
        self.last_camera_raw_gloss_sequence = []
        self.last_camera_expression = {
            "version": "facial-expression-v1",
            "state": "unknown",
            "confidence": 0.0,
            "face_detected": False,
            "stable_frames": 0,
            "scores": {"happy": 0.0, "angry": 0.0},
        }
        self._expression_history = deque(maxlen=90)
        self._expression_missing_frames = 0
        self.last_stage1_sentence = ""
        self.last_stage2_result = None
        self.playback_gloss_sequence = []
        self.stage2_status = "idle"
        self.stage2_in_progress = False
        self._stage2_lock = threading.Lock()
        self._stage2_job_id = 0
        # 每次開啟新的辨識頁面都會遞增；讓上一頁仍在背景執行的
        # LLM / Text-to-Gloss 回呼無法把舊結果寫回新的辨識工作階段。
        self._recognition_session_id = 0

        self.system_instruction = """
        你是一個專業的台灣手語(TSL)翻譯員，負責將一連串辨識出的手語單字（Glosses）重組並潤飾成一句自然、通順的繁體中文日常用語。
        注意：常見的固定複合詞（如親屬稱謂、專有名詞）已在前端比對規則庫合併過，你收到的詞通常已是合併後的結果，不需要再自己組合。

        【處理規則】
        1. 容錯與去重：輸入由即時影像辨識產生，可能包含短時間重複跳動或無意義雜訊字（如「物」）。請自動過濾重複詞與贅字。
        2. 語序調整：手語常將時間副詞放句首、動詞放句尾，請依中文口語習慣調整語序（例：["昨天","我","學校","去"] -> 我昨天去學校。["明天","雨","下"] -> 明天會下雨。）
        3. 問候語與疑問句：轉換成道地口語（例：["早上","平安","好"] -> 早安，你好。["你","吃飯","已經"] -> 你吃過飯了嗎？）
        4. 語氣與否定：正確處理強調詞與否定語序（例：["爸爸","生氣","很"] -> 爸爸很生氣。["我","不是"] -> 不是我。）
        5. 人稱與狀態句：補上必要的「是」等動詞（例：["我們","學生"] -> 我們是學生。）
        6. 混淆詞：方括號/斜線（如 [A/B/C]）表示同一個辨識位置的候選。先以整句語意、語法與常識從每組挑選最合理的一個；只在該組所有選項都與整句衝突、重複或明顯是雜訊時才丟棄整組。若候選可以組成另一個合理子句，不可因前半句已完整就刪除後半句。絕對不保留括號與斜線（例：["你好","[先生/謝謝]"] -> 你好，先生。["[捷運/火車]","搭","我","學校","去"] -> 我搭捷運去學校。["[我/星期六]","[是/四]","[聾/聾人]"] -> 我是聾人。）
        7. 全句一致性：完成初稿後，重新檢查每個詞是否真的支持同一個意思。保留所有能形成同一事件或相鄰事件的語意；輸入若包含兩個合理子句，輸出要保留兩個子句，不要只選較短的前半句。若候選仍造成兩種不同但都合理的句意，分別放入 sentences 的兩個候選句；不要為了產生第二句而新增不存在的實質內容。
        7a. 若輸入含有多個 [候選/候選]，且至少有兩種完整、合理的解讀，務必輸出兩個不同的 sentences，讓 UI 後續提供選擇；第二句只能改變候選解讀，不可任意補入未辨識的實質詞。
        8. 邊界條件：語意極不完整時仍輸出最自然的短句，不要拒答，也不要腦補不存在的背景資訊。
        9. 表情線索：輸入可能包含 Face Mesh 推估的 happy、angry 或 neutral。表情只是輔助語氣與強度的線索，不是額外的手語詞彙。只有在 confidence 足夠且 stable_frames 足夠時才調整語氣；不要因表情自行新增事件、人物或內容。若 state 是 unknown，忽略表情線索。

        【輸出格式】
        只能回傳 JSON 物件，格式為 {"sentences": ["候選句一", "候選句二"]}。
        當候選詞可能造成不同句意時，請提供最多兩個真正不同的候選句，並保留能形成另一個完整子句的詞；不可因前半句已完整就刪除後半句。只有一種合理解讀時可只回傳一個句子，不要複製同一句湊數，也不要為了產生第二句而新增不存在的人物、事件、地點、時間或詞彙。
        每個 sentences 元素只放自然中文句子與必要標點，絕對不包含解釋、分析、原始 Gloss、候選括號或引言。
        """

    @staticmethod
    def _normalise_expression_context(expression_context=None):
        """Keep the LLM context small, stable, and JSON serialisable."""
        context = expression_context if isinstance(expression_context, dict) else {}
        scores = context.get("scores") if isinstance(context.get("scores"), dict) else {}

        def safe_float(value, default=0.0):
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        state = str(context.get("state", "unknown")).strip().lower()
        if state not in {"happy", "angry", "neutral", "unknown"}:
            state = "unknown"
        confidence = max(0.0, min(1.0, safe_float(context.get("confidence", 0.0))))
        try:
            stable_frames = max(0, int(context.get("stable_frames", 0)))
        except (TypeError, ValueError):
            stable_frames = 0
        return {
            "version": str(context.get("version", "facial-expression-v1")),
            "state": state,
            "confidence": round(confidence, 3),
            "face_detected": bool(context.get("face_detected", False)),
            "stable_frames": stable_frames,
            "scores": {
                "happy": round(max(0.0, min(1.0, safe_float(scores.get("happy", 0.0)))), 3),
                "angry": round(max(0.0, min(1.0, safe_float(scores.get("angry", 0.0)))), 3),
            },
        }

    def update_expression(self, feature_values, active=True):
        """Record the current stable face state without changing word logic."""
        if not isinstance(feature_values, dict):
            return
        # Do not let a user's idle facial expression become the context for a
        # later sign. Once a Gloss batch exists, keep collecting through the
        # no-hands grace period so the final expression is still available.
        if not active and not self.word_buffer:
            self._expression_history.clear()
            self._expression_missing_frames = 0
            return
        if not feature_values.get("face_detected_FACE", False):
            self._expression_missing_frames += 1
            if self._expression_missing_frames >= 5:
                self._expression_history.clear()
            return
        self._expression_missing_frames = 0
        context = self._normalise_expression_context({
            "state": feature_values.get("expression_state_FACE", "unknown"),
            "confidence": feature_values.get("expression_confidence_FACE", 0.0),
            "face_detected": True,
            "stable_frames": feature_values.get("expression_stable_frames_FACE", 0),
            "scores": {
                "happy": feature_values.get("face_smile_score_FACE", 0.0),
                "angry": feature_values.get("face_angry_score_FACE", 0.0),
            },
        })
        self._expression_history.append(context)

    def _summarise_expression_history(self):
        """Choose the dominant expression for one Gloss translation batch."""
        if not self._expression_history:
            return self._normalise_expression_context()

        counts = {state: 0 for state in ("happy", "angry", "neutral")}
        for context in self._expression_history:
            state = context["state"]
            if state in counts:
                counts[state] += 1
        if not any(counts.values()):
            return self._normalise_expression_context()
        state = max(counts, key=counts.get)
        selected = [item for item in self._expression_history if item["state"] == state]
        total = max(1, len(selected))
        confidence = sum(item["confidence"] for item in selected) / total
        scores = {
            name: sum(item["scores"].get(name, 0.0) for item in selected) / total
            for name in ("happy", "angry")
        }
        return self._normalise_expression_context({
            "version": "facial-expression-v1",
            "state": state,
            "confidence": confidence,
            "face_detected": True,
            "stable_frames": max(item["stable_frames"] for item in selected),
            "scores": scores,
        })

    @staticmethod
    def _build_llm_input(words_to_translate, expression_context):
        context = TranslationWorker._normalise_expression_context(expression_context)
        expression_json = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        return (
            f"請翻譯以下手語單字：{words_to_translate}\n"
            f"輔助表情線索（不可視為額外手語詞彙）：{expression_json}"
        )

    @staticmethod
    def _normalise_sentence_candidates(raw_candidates):
        """Normalize a provider response to at most two distinct sentences."""
        if isinstance(raw_candidates, str):
            raw_candidates = [raw_candidates]
        if not isinstance(raw_candidates, (list, tuple)):
            return []
        candidates = []
        for raw in raw_candidates:
            sentence = str(raw or "").strip()
            if sentence and sentence not in candidates:
                candidates.append(sentence)
            if len(candidates) >= 2:
                break
        return candidates

    def add_word(self, word, raw_word=None):
        if word is None:
            return
        clean_word = str(word).strip()
        if not clean_word:
            return
        # Keep a multi-sentence result stable until the user chooses one.
        # Continuing camera frames must not replace the candidate list before
        # the browser has a chance to render the choice buttons.
        with self._sentence_candidates_lock:
            if len(self.sentence_candidates) > 1 and self.selected_sentence_index is None:
                return
        if clean_word != self.last_added_word or (time.time() - self.last_word_time > self.debounce_time):
            self.word_buffer.append(clean_word)
            self.raw_word_buffer.append(str(raw_word).strip() if raw_word else clean_word)
            self.last_added_word = clean_word
            self.last_word_time = time.time()
            self.final_sentence = ""
            with self._sentence_candidates_lock:
                self.sentence_candidates = []
                self.selected_sentence_index = None
            self._append_history("camera_gloss", {
                "gloss": clean_word,
                "raw_gloss": str(raw_word).strip() if raw_word else clean_word,
            })
            print(f"[翻譯雷達] 目前收集單字: {self.word_buffer}")

    #6/24
    def replace_tail_words(self, consumed_count, merged_word, raw_word=None, now=None):
        if consumed_count > 0:
            self.word_buffer = self.word_buffer[:-consumed_count]
            self.raw_word_buffer = self.raw_word_buffer[:-consumed_count]

        if merged_word is None:
            return
        clean_word = str(merged_word).strip()
        self.word_buffer.append(clean_word)
        self.raw_word_buffer.append(str(raw_word).strip() if raw_word else clean_word)
        self.last_added_word = clean_word
        self.last_word_time = now if now is not None else time.time()
        self.final_sentence = ""
        with self._sentence_candidates_lock:
            self.sentence_candidates = []
            self.selected_sentence_index = None

    def _append_history(self, event, data):
        if self.history_writer is None:
            return
        if not self.history_writer.append(event, data):
            logger.warning("無法寫入 gloss history event=%s", event)

    @staticmethod
    def _compare_gloss_sequences(original_sequence, converted_sequence):
        """Compare content without requiring the two stages to share order."""
        original = [normalize_output_word(word) for word in (original_sequence or [])]
        converted = [normalize_output_word(word) for word in (converted_sequence or [])]
        original = [word for word in original if word]
        converted = [word for word in converted if word]

        original_counts = {}
        converted_counts = {}
        for word in original:
            original_counts[word] = original_counts.get(word, 0) + 1
        for word in converted:
            converted_counts[word] = converted_counts.get(word, 0) + 1

        missing = []
        for word, count in original_counts.items():
            missing.extend([word] * max(0, count - converted_counts.get(word, 0)))
        extra = []
        for word, count in converted_counts.items():
            extra.extend([word] * max(0, count - original_counts.get(word, 0)))

        matched = sum(min(count, converted_counts.get(word, 0)) for word, count in original_counts.items())
        overlap = matched / len(original) if original else None
        return {
            "original_count": len(original),
            "converted_count": len(converted),
            "matched_count": matched,
            "overlap": overlap,
            "missing_from_stage2": missing,
            "extra_in_stage2": extra,
        }

    def _run_stage2(self, sentence, source, fallback_gloss_sequence, job_id):
        global latest_llm_sentence, llm_status
        try:
            result = self.text_to_gloss_converter.convert(sentence)
            result["source"] = source
            result["fallback_gloss_sequence"] = list(fallback_gloss_sequence or [])
            result["comparison"] = self._compare_gloss_sequences(
                fallback_gloss_sequence,
                result.get("gloss_sequence", []),
            )

            # A valid Stage 2 result is preferred. If it fails or contains
            # unknown terms, the preserved camera sequence remains available.
            if result.get("gloss_sequence") and not result.get("unsupported_words"):
                playback_sequence = list(result["gloss_sequence"])
                fallback_used = False
            elif fallback_gloss_sequence:
                playback_sequence = list(fallback_gloss_sequence)
                fallback_used = True
                result["fallback_reason"] = "stage2_empty_or_unsupported"
            else:
                playback_sequence = []
                fallback_used = False

            result["playback_gloss_sequence"] = playback_sequence
            result["fallback_used"] = fallback_used
            # Every completed request is kept in the append-only history,
            # including a result that became stale because a newer request
            # started before this one returned.
            self._append_history("stage2_result", result)
            with self._stage2_lock:
                if job_id != self._stage2_job_id:
                    return
                self.last_stage2_result = result
                self.playback_gloss_sequence = playback_sequence
                self.stage2_status = "completed_fallback" if fallback_used else "completed"
                self.stage2_in_progress = False

            if source.startswith("camera_stage1"):
                latest_llm_sentence = str(result.get("sentence") or sentence).strip()
                llm_status = "done"

            print(f"[Text-to-Gloss] 完成 source={source} gloss={result.get('gloss_text', '')}")
        except Exception as exc:
            fallback = list(fallback_gloss_sequence or [])
            error_record = {
                "source": source,
                "sentence": sentence,
                "error": str(exc),
                "fallback_gloss_sequence": fallback,
            }
            self._append_history("stage2_error", error_record)
            with self._stage2_lock:
                if job_id != self._stage2_job_id:
                    return
                self.last_stage2_result = {
                    **error_record,
                    "gloss_sequence": [],
                    "gloss_text": "",
                    "unsupported_words": [],
                    "playback_gloss_sequence": fallback,
                    "fallback_used": bool(fallback),
                }
                self.playback_gloss_sequence = fallback
                self.stage2_status = "failed_fallback" if fallback else "failed"
                self.stage2_in_progress = False
            if source.startswith("camera_stage1"):
                latest_llm_sentence = str(sentence or "").strip()
                llm_status = "done"
            logger.warning(
                "[Text-to-Gloss] 第二階段失敗，保留第一階段句子並使用原始 Gloss 備援 "
                "source=%s error=%s",
                source,
                type(exc).__name__,
            )

    def _start_stage2(self, sentence, source="camera_stage1", fallback_gloss_sequence=None):
        global latest_llm_sentence, llm_status
        sentence = str(sentence or "").strip()
        fallback_gloss_sequence = list(fallback_gloss_sequence or [])
        if not sentence:
            return None

        with self._stage2_lock:
            self._stage2_job_id += 1
            job_id = self._stage2_job_id
            self.stage2_status = "pending"
            self.stage2_in_progress = True
            self.last_stage2_result = None

        if self.text_to_gloss_converter is None:
            with self._stage2_lock:
                self.stage2_status = "unavailable_fallback" if fallback_gloss_sequence else "unavailable"
                self.stage2_in_progress = False
                self.playback_gloss_sequence = fallback_gloss_sequence
            self._append_history("stage2_unavailable", {
                "source": source,
                "sentence": sentence,
                "fallback_gloss_sequence": fallback_gloss_sequence,
            })
            if source.startswith("camera_stage1"):
                latest_llm_sentence = sentence
                llm_status = "done"
            return job_id

        threading.Thread(
            target=self._run_stage2,
            args=(sentence, source, fallback_gloss_sequence, job_id),
            daemon=True,
        ).start()
        return job_id

    def submit_text_input(self, sentence, source="text"):
        """Public entry point for future text and speech-to-text UI inputs."""
        return self._start_stage2(sentence, source=source, fallback_gloss_sequence=[])

    def convert_text_sync(self, sentence, source="text"):
        """同步執行文字轉 Gloss，供 Flask 文字輸入 API 使用。"""
        sentence = str(sentence or "").strip()
        if not sentence or self.text_to_gloss_converter is None:
            return None
        with self._stage2_lock:
            self._stage2_job_id += 1
            job_id = self._stage2_job_id
            self.stage2_status = "pending"
            self.stage2_in_progress = True
            self.last_stage2_result = None
        self._run_stage2(sentence, source, [], job_id)
        with self._stage2_lock:
            if job_id != self._stage2_job_id:
                return None
            return self.last_stage2_result

    def get_sentence_candidates(self):
        """Return the current first-stage sentence options for a future UI."""
        with self._sentence_candidates_lock:
            return list(self.sentence_candidates)

    def _is_recognition_session_current(self, session_id):
        with self._sentence_candidates_lock:
            return session_id == self._recognition_session_id

    def reset_pending_recognition(self):
        """Clear all transient recognition state before a brand-new page session."""
        global latest_llm_sentence, llm_status

        with self._sentence_candidates_lock:
            self._recognition_session_id += 1
            self.word_buffer.clear()
            self.raw_word_buffer.clear()
            self.sentence_candidates = []
            self.selected_sentence_index = None

        self.final_sentence = ""
        self.last_added_word = ""
        self.last_stage1_sentence = ""
        self.last_camera_gloss_sequence = []
        self.last_camera_raw_gloss_sequence = []
        self.last_camera_expression = self._normalise_expression_context(None)
        self._expression_history.clear()
        self._expression_missing_frames = 0
        self.is_translating = False
        self.last_word_time = time.time()
        self.last_hands_seen_time = time.time()
        self.translation_done_time = 0

        with self._stage2_lock:
            # Invalidate callbacks from the previous Text-to-Gloss job.
            self._stage2_job_id += 1
            self.last_stage2_result = None
            self.playback_gloss_sequence = []
            self.stage2_status = "idle"
            self.stage2_in_progress = False

        latest_llm_sentence = ""
        llm_status = "idle"

    def select_sentence_candidate(self, index):
        """Select a first-stage sentence and send it through Stage 2.

        The current flow still starts Stage 2 with candidate 0 for backward
        compatibility. A future button can call this method with index 0 or 1;
        the Stage 2 job id then makes the newest selection authoritative.
        """
        try:
            candidate_index = int(index)
        except (TypeError, ValueError):
            raise ValueError("候選句索引必須是 0 或 1")

        global latest_llm_sentence, llm_status
        with self._sentence_candidates_lock:
            if candidate_index < 0 or candidate_index >= len(self.sentence_candidates):
                raise IndexError("候選句索引超出範圍")
            sentence = self.sentence_candidates[candidate_index]
            self.selected_sentence_index = candidate_index

        self.final_sentence = sentence
        self.last_stage1_sentence = sentence
        fallback = list(self.last_camera_gloss_sequence)
        latest_llm_sentence = ""
        llm_status = "translating"
        self._append_history("stage1_candidate_selected", {
            "candidate_index": candidate_index,
            "sentence": sentence,
        })
        print(f"[LLM] 已選擇候選句 {candidate_index + 1}: {sentence}")
        self._start_stage2(
            sentence,
            source="camera_stage1_candidate",
            fallback_gloss_sequence=fallback,
        )
        return sentence

    def get_playback_gloss_sequence(self):
        with self._stage2_lock:
            return list(self.playback_gloss_sequence)

    def _call_llm(
        self,
        words_to_translate,
        original_gloss_sequence=None,
        expression_context=None,
        session_id=None,
    ):
        global latest_llm_sentence, llm_status
        if session_id is None:
            with self._sentence_candidates_lock:
                session_id = self._recognition_session_id
        if not self._is_recognition_session_current(session_id):
            return
        self.is_translating = True
        llm_status = "translating"
        latest_llm_sentence = ""
        with self._sentence_candidates_lock:
            self.sentence_candidates = []
            self.selected_sentence_index = None
        original_gloss_sequence = list(original_gloss_sequence or words_to_translate or [])
        expression_context = self._normalise_expression_context(expression_context)
        self.last_camera_expression = expression_context

        def finish_translation(sentences, provider, model):
            global latest_llm_sentence, llm_status
            candidates = self._normalise_sentence_candidates(sentences)
            if not candidates:
                raise ValueError("LLM 沒有產生有效的候選句")
            with self._sentence_candidates_lock:
                if session_id != self._recognition_session_id:
                    return False
                self.sentence_candidates = list(candidates)
                self.selected_sentence_index = 0 if len(candidates) == 1 else None
            sentence = candidates[0]
            # For multiple candidates, wait for the UI selection before
            # starting Stage 2 or exposing a sentence to the conversation log.
            self.final_sentence = sentence if len(candidates) == 1 else ""
            self.last_camera_gloss_sequence = list(words_to_translate)
            self.last_camera_raw_gloss_sequence = list(original_gloss_sequence)
            self.last_stage1_sentence = sentence if len(candidates) == 1 else ""
            if len(candidates) == 1:
                self._append_history("stage1_sentence", {
                    "source": "camera",
                    "provider": provider,
                    "model": model,
                    "gloss_sequence": list(words_to_translate),
                    "raw_gloss_sequence": list(original_gloss_sequence),
                    "expression": expression_context,
                    "sentence": sentence,
                    "sentence_candidates": list(candidates),
                })
            if len(candidates) > 1:
                llm_status = "awaiting_choice"
                print(f"[LLM] 翻譯完成，等待使用者選擇 (provider: {provider}, model: {model})")
                print(f"[LLM] 候選句: 1) {candidates[0]}  2) {candidates[1]}")
            else:
                print(f"[LLM] 翻譯成功 🎉 (provider: {provider}, model={model}): {sentence}")
                self._start_stage2(
                    sentence,
                    source="camera_stage1",
                    fallback_gloss_sequence=list(words_to_translate),
                )
            return True

        def gemini_error_detail(response, api_key):
            try:
                error = response.json().get("error", {})
                message = str(error.get("message", "")).strip()
            except (ValueError, TypeError, AttributeError):
                return ""
            if api_key:
                message = message.replace(api_key, "[redacted]")
            return message[:180]

        try:
            if not self.use_real_api:
                time.sleep(1) 
                if not self._is_recognition_session_current(session_id):
                    return
                self.final_sentence = f"[測試翻譯] {' '.join(words_to_translate)}"
                with self._sentence_candidates_lock:
                    self.sentence_candidates = [self.final_sentence]
                    self.selected_sentence_index = 0
                self.last_camera_gloss_sequence = list(words_to_translate)
                self.last_camera_raw_gloss_sequence = list(original_gloss_sequence)
                self.last_stage1_sentence = self.final_sentence
                self._append_history("stage1_sentence", {
                    "source": "camera_test_mode",
                    "gloss_sequence": list(words_to_translate),
                    "raw_gloss_sequence": list(original_gloss_sequence),
                    "expression": expression_context,
                    "sentence": self.final_sentence,
                    "sentence_candidates": [self.final_sentence],
                })
                self._start_stage2(
                    self.final_sentence,
                    source="camera_stage1_test_mode",
                    fallback_gloss_sequence=list(words_to_translate),
                )
            else:
                print(f"[LLM] 發送雲端請求: {words_to_translate}...")
                fallback_models = load_models()
                llm_input = self._build_llm_input(words_to_translate, expression_context)
                payload = {
                    "systemInstruction": {
                        "parts": [{"text": self.system_instruction}]
                    },
                    "contents": [
                        {"parts": [{"text": llm_input}]}
                    ],
                    "generationConfig": {
                        "temperature": 0.2,
                        "maxOutputTokens": 200,
                        "responseMimeType": "application/json",
                        "responseSchema": {
                            "type": "OBJECT",
                            "properties": {
                                "sentences": {
                                    "type": "ARRAY",
                                    "items": {"type": "STRING"},
                                    "maxItems": 2,
                                }
                            },
                            "required": ["sentences"]
                        }
                    }
                }

                request_deadline = time.monotonic() + TOTAL_REQUEST_TIMEOUT
                gemini_api_key = str(self.api_key or "").strip()
                last_error = "沒有可用的 API provider 或金鑰"

                for provider in load_provider_order():
                    remaining_time = request_deadline - time.monotonic()
                    if remaining_time <= 0:
                        print("⚠️ API provider 備援已達總等待上限，停止本次請求。")
                        break

                    if provider == "cgu":
                        provider_api_key = load_cgu_api_key()
                        if not provider_api_key:
                            continue
                        for current_model in load_cgu_models():
                            remaining_time = request_deadline - time.monotonic()
                            if remaining_time <= 0:
                                break
                            try:
                                result = cgu_generate_json(
                                    api_key=provider_api_key,
                                    model=current_model,
                                    instructions=self.system_instruction,
                                    input_text=llm_input,
                                    schema_name="sign_language_translation",
                                    schema={
                                        "type": "object",
                                        "properties": {"sentences": {"type": "array", "items": {"type": "string"}, "maxItems": 2}},
                                        "required": ["sentences"],
                                        "additionalProperties": False,
                                    },
                                    timeout=min(CGU_REQUEST_TIMEOUT, remaining_time),
                                    max_output_tokens=200,
                                )
                                sentences = self._normalise_sentence_candidates(result.get("sentences"))
                                if not sentences:
                                    sentences = self._normalise_sentence_candidates(result.get("sentence"))
                                if not sentences:
                                    raise CGUGatewayError("CGU Gateway 回傳的候選句是空白")
                                finish_translation(sentences, provider, current_model)
                                return
                            except CGUGatewayError as exc:
                                last_error = str(exc)
                                print(f"⚠️ [CGU Gateway/{current_model}] {last_error}，切換下一個模型...")
                                continue

                    if provider == "gemma":
                        # The project's Gemma is a school-hosted model exposed
                        # by MercuryAPI. Keep it off Google's endpoint so it
                        # does not consume Google AI Studio quota.
                        provider_api_key = load_cgu_api_key()
                        if not provider_api_key:
                            continue
                        for current_model in load_gemma_models():
                            remaining_time = request_deadline - time.monotonic()
                            if remaining_time <= 0:
                                break
                            try:
                                result = cgu_generate_json(
                                    api_key=provider_api_key,
                                    model=current_model,
                                    instructions=self.system_instruction,
                                    input_text=llm_input,
                                    schema_name="sign_language_translation",
                                    schema={
                                        "type": "object",
                                        "properties": {"sentences": {"type": "array", "items": {"type": "string"}, "maxItems": 2}},
                                        "required": ["sentences"],
                                        "additionalProperties": False,
                                    },
                                    timeout=min(CGU_REQUEST_TIMEOUT, remaining_time),
                                    max_output_tokens=200,
                                )
                                sentences = self._normalise_sentence_candidates(result.get("sentences"))
                                if not sentences:
                                    sentences = self._normalise_sentence_candidates(result.get("sentence"))
                                if not sentences:
                                    raise CGUGatewayError("Gemma Gateway 回傳的候選句是空白")
                                finish_translation(sentences, provider, current_model)
                                return
                            except CGUGatewayError as exc:
                                last_error = str(exc)
                                print(f"⚠️ [Gemma/MercuryAPI/{current_model}] {last_error}，切換 CGU 備援...")
                                continue

                    if provider == "gemini":
                        if not gemini_api_key:
                            continue
                        current_models = fallback_models
                        for current_model in current_models:
                            url = f"https://generativelanguage.googleapis.com/v1beta/models/{current_model}:generateContent"
                            headers = {
                                "Content-Type": "application/json",
                                "x-goog-api-key": gemini_api_key,
                            }
                            for attempt in range(1, GEMINI_MAX_ATTEMPTS + 1):
                                remaining_time = request_deadline - time.monotonic()
                                if remaining_time <= 0:
                                    print("⚠️ Gemini 備援翻譯已達總等待上限，停止本次請求。")
                                    break
                                try:
                                    configure_model_thinking(payload, current_model)
                                    response = requests.post(
                                        url,
                                        headers=headers,
                                        json=payload,
                                        timeout=min(
                                            MODEL_REQUEST_TIMEOUT,
                                            remaining_time,
                                        ),
                                    )
                                    if response.status_code != 200:
                                        last_error = f"{provider} {current_model}: HTTP {response.status_code}"
                                        detail = gemini_error_detail(response, gemini_api_key)
                                        suffix = f"；{detail}" if detail else ""
                                        retryable = response.status_code in GEMINI_RETRY_STATUS_CODES
                                        if retryable and attempt < GEMINI_MAX_ATTEMPTS:
                                            print(f"⚠️ [{current_model}] 狀態碼 {response.status_code}{suffix}，短暫等待後重試...")
                                            time.sleep(min(GEMINI_RETRY_BACKOFF_SECONDS * attempt, max(0.0, request_deadline - time.monotonic())))
                                            continue
                                        print(f"⚠️ [{current_model}] 狀態碼 {response.status_code}{suffix}，切換備援模型...")
                                        break

                                    data = response.json()
                                    raw_text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                                    try:
                                        parsed = json.loads(raw_text)
                                        sentences = self._normalise_sentence_candidates(parsed.get("sentences"))
                                        if not sentences:
                                            sentences = self._normalise_sentence_candidates(parsed.get("sentence"))
                                    except (json.JSONDecodeError, AttributeError):
                                        sentences = self._normalise_sentence_candidates(raw_text)
                                    if not sentences:
                                        last_error = f"{provider} {current_model}: 空白候選句回應"
                                        break
                                    finish_translation(sentences, provider, current_model)
                                    return
                                except requests.exceptions.Timeout:
                                    last_error = f"{provider} {current_model}: timeout"
                                    if attempt < GEMINI_MAX_ATTEMPTS and time.monotonic() < request_deadline:
                                        print(f"⚠️ [{current_model}] 請求超時，短暫等待後重試 ({attempt}/{GEMINI_MAX_ATTEMPTS})...")
                                        time.sleep(min(GEMINI_RETRY_BACKOFF_SECONDS * attempt, max(0.0, request_deadline - time.monotonic())))
                                        continue
                                    print(f"⚠️ [{current_model}] 請求超時，切換備援模型...")
                                    break
                                except requests.exceptions.ConnectionError:
                                    last_error = f"{provider} {current_model}: connection error"
                                    if attempt < GEMINI_MAX_ATTEMPTS and time.monotonic() < request_deadline:
                                        print(f"⚠️ [{current_model}] 網路連線失敗，短暫等待後重試 ({attempt}/{GEMINI_MAX_ATTEMPTS})...")
                                        time.sleep(min(GEMINI_RETRY_BACKOFF_SECONDS * attempt, max(0.0, request_deadline - time.monotonic())))
                                        continue
                                    print(f"⚠️ [{current_model}] 網路連線失敗，切換備援模型...")
                                    break
                                except Exception as exc:
                                    last_error = f"{provider} {current_model}: {type(exc).__name__}"
                                    print(f"⚠️ [{current_model}] 回應處理失敗，切換備援模型...")
                                    break

                print(f"\n🚨 [LLM 錯誤] 所有 provider 都失敗：{last_error}")
                if self._is_recognition_session_current(session_id):
                    self.final_sentence = "伺服器忙碌中，請稍後再試"
                
        except Exception as e:
            print(f"\n🚨 [LLM 未知錯誤] 翻譯失敗: {e}")
            if self._is_recognition_session_current(session_id):
                self.final_sentence = "發生未知錯誤(看終端機)"
        finally:
            # Keep the existing Web polling state in sync with offline/error results.
            if self._is_recognition_session_current(session_id):
                if not self.stage2_in_progress and self.final_sentence:
                    latest_llm_sentence = self.final_sentence
                    llm_status = "done"
                self.is_translating = False
                self.last_added_word = "" 
                self.translation_done_time = time.time() 

    def check_and_translate(self, hands_present=False, force=False):
        with self._sentence_candidates_lock:
            if len(self.sentence_candidates) > 1 and self.selected_sentence_index is None:
                return
            session_id = self._recognition_session_id
        if self.final_sentence and not self.is_translating:
            if time.time() - self.translation_done_time > self.display_duration:
                self.final_sentence = ""

        if hands_present:
            self.last_hands_seen_time = time.time()

        if len(self.word_buffer) > 0 and not self.is_translating:
            no_hands_trigger = (not hands_present) and (time.time() - self.last_hands_seen_time > self.translate_delay)
            timeout_trigger = (time.time() - self.last_word_time > 5.0)

            if force or no_hands_trigger or timeout_trigger:
                words_to_translate = list(self.word_buffer)
                if self.candidate_merger is not None:
                    merged_words = self.candidate_merger(words_to_translate)
                    if merged_words != words_to_translate:
                        words_to_translate = merged_words
                        self.word_buffer = list(merged_words)
                        print(f"[翻譯雷達] 合併混淆候選: {self.word_buffer}")
                original_gloss_sequence = list(self.raw_word_buffer or self.word_buffer)
                expression_context = self._summarise_expression_history()
                self.last_camera_gloss_sequence = list(words_to_translate)
                self.last_camera_raw_gloss_sequence = list(original_gloss_sequence)
                self.last_camera_expression = expression_context
                self._append_history("camera_gloss_batch", {
                    "gloss_sequence": words_to_translate,
                    "raw_gloss_sequence": original_gloss_sequence,
                    "expression": expression_context,
                })
                self.word_buffer.clear()
                self.raw_word_buffer.clear()
                self._expression_history.clear()
                threading.Thread(
                    target=self._call_llm,
                    args=(words_to_translate, original_gloss_sequence, expression_context, session_id),
                    daemon=True,
                ).start()

# 高速相機擷取執行緒：前端串流與辨識迴圈共用最新畫面，避免兩個執行緒同時讀取 VideoCapture。
raw_camera_frame = None
raw_frame_id = 0
raw_frame_lock = threading.Lock()

def camera_capture_worker(cap):
    global raw_camera_frame, raw_frame_id, latest_frame
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        frame = cv2.flip(frame, 1)
        with frame_lock:
            latest_frame = frame.copy()
        with raw_frame_lock:
            raw_camera_frame = frame
            raw_frame_id += 1

# ==========================================
# ⭐ 主程式 (大幅修改)
# ==========================================
def main():
    # 只保留主控台輸出，不會在專案內建立 log 檔。
    app_base_dir = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    setup_logging(app_base_dir)
    print("[追蹤雷達] 5. 進入 main() 主程式區塊...")
    logger.info("主程式啟動")

    # .env 不建議打包進 exe，請放在 exe 同一層或專案資料夾中。
    load_dotenv(resource_path(".env"))
    api_key = os.getenv("GEMINI_API_KEY")
    
    # ========================================
    # ⭐ 新增：載入 LSTM 模型
    # ========================================
    try:
        # label_map.json 的索引順序必須與模型訓練時的 class index 一致。
        # 若標籤帶有 _A / _B 等後綴，下面會在模型類別數相符時合併成最終詞。
        label_map_path = resource_path("label_map.json")
        with open(label_map_path, "r", encoding="utf-8") as f:
            raw_idx2label = {int(k): v for k, v in json.load(f).items()}

        with open(resource_path("model_contract.json"), "r", encoding="utf-8") as f:
            model_contract = json.load(f)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        TOTAL_DIM = AI_TENSOR_DIM
        SEQ_LEN = 30

        state_dict = torch.load(resource_path("sign_lstm.pth"), map_location=device)
        model_class_count = state_dict["fc.weight"].shape[0]

        with open(label_map_path, "rb") as f:
            label_map_hash = hashlib.sha256(f.read()).hexdigest()
        contract_checks = {
            "input_dim": TOTAL_DIM,
            "sequence_length": SEQ_LEN,
            "class_count": model_class_count,
            "tensor_layout": AI_TENSOR_LAYOUT_VERSION,
            "label_map_sha256": label_map_hash,
        }
        mismatches = {
            key: (model_contract.get(key), actual)
            for key, actual in contract_checks.items()
            if model_contract.get(key) != actual
        }
        if mismatches:
            raise ValueError(f"模型契約不一致: {mismatches}")

        clean_labels = []
        for i in sorted(raw_idx2label):
            clean_word = raw_idx2label[i].split('_')[0]
            if clean_word not in clean_labels:
                clean_labels.append(clean_word)

        if model_class_count == len(clean_labels):
            idx2label = {i: word for i, word in enumerate(clean_labels)}
            if len(raw_idx2label) != len(clean_labels):
                print(f"ℹ️ label_map 有 {len(raw_idx2label)} 個手型標籤，合併 _A/_B 後為 {len(clean_labels)} 個 LSTM 輸出詞")
                logger.info(
                    "label_map 手型標籤已合併 raw=%s clean=%s",
                    len(raw_idx2label),
                    len(clean_labels),
                )
        elif model_class_count == len(raw_idx2label):
            idx2label = raw_idx2label
        else:
            print(f"⚠️ label_map 有 {len(raw_idx2label)} 個手型標籤、合併後 {len(clean_labels)} 個詞，但 LSTM 模型是 {model_class_count} 類；AI 流將使用可對應的前 {model_class_count} 類")
            logger.warning(
                "label_map 類別數與模型不一致 raw=%s clean=%s model=%s",
                len(raw_idx2label),
                len(clean_labels),
                model_class_count,
            )
            idx2label = {
                i: raw_idx2label.get(i, f"class_{i}").split('_')[0]
                for i in range(model_class_count)
            }
        
        model = SignRNN(TOTAL_DIM, 128, 2, model_class_count).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        
        sequence_buffer = deque(maxlen=SEQ_LEN)
        print(f"✅ LSTM 模型已載入 (裝置: {device})")
        logger.info("LSTM 模型已載入 device=%s input_dim=%s seq_len=%s", device, TOTAL_DIM, SEQ_LEN)
        lstm_enabled = True
    except Exception as e:
        print(f"⚠️ LSTM 模型載入失敗: {e}")
        print("⚠️ 系統將只使用 B 流邏輯判斷")
        logger.exception("LSTM 模型載入失敗，系統改用 B 流邏輯判斷")
        lstm_enabled = False
    
    
    # ========================================
    # 初始化模組
    # ========================================
    a_stream_extractor = AStreamFeatureExtractor()

    # ========================================
    # 初始化模組
    # ========================================
    print("[追蹤雷達] 5-A. 開始初始化 BStreamGestureMatcher...")
    b_stream_matcher = BStreamGestureMatcher(excel_path=resource_path("database.xlsx"))
    print("[追蹤雷達] 5-B. BStreamGestureMatcher 初始化成功！")
    
    # ⭐ 新增：決策融合器
    print("[追蹤雷達] 5-C. 開始初始化 DecisionFusion...")
    decision_fusion = DecisionFusion()
    
    print("[追蹤雷達] 5-D. 開始初始化 CompoundPhraseResolver...")
    compound_resolver = CompoundPhraseResolver(
        resource_path("database.xlsx"),
        sheet_name="工作表3",
        source_col="Unnamed: 0",
        output_col="中文",
    )
    print("[追蹤雷達] 5-E. CompoundPhraseResolver 初始化成功！")

    try:
        print("[追蹤雷達] 5-F. 嘗試執行 Excel X光機 讀取...")
        df = pd.read_excel(resource_path("database.xlsx"), sheet_name="工作表3")
        print("\n" + "="*50)
        print("🔍 [Excel X光機] 檢查 B 流讀取到的規則：")
        for idx, row in df.iterrows():
            word = str(row.get('中文', '')).strip()
            if word in ['你', '我', '平安', '謝謝']:
                condition = row.get('MediaPipe 關鍵特徵', '【找不到這個欄位】')
                print(f"👉 單字: {word}")
                print(f"   真實條件: [{condition}]")
        print("="*50 + "\n")
        print("[追蹤雷達] 5-G. Excel X光機 執行完畢！")
    except Exception as e:
        print(f"⚠️ 無法啟動 Excel X光機: {e}")

    print("[追蹤雷達] 6. 準備初始化 MediaPipe 視覺引擎...")
    mp_pose = mp.solutions.pose
    mp_hands = mp.solutions.hands
    mp_face_mesh = mp.solutions.face_mesh  # ⭐ 新增
    mp_drawing = mp.solutions.drawing_utils
    
    pose = mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)
    hands = mp_hands.Hands(max_num_hands=2, 
                           min_detection_confidence=0.5,   
                           min_tracking_confidence=0.5)
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )  # ⭐ 新增
    # 新版表情模組獨立處理幾何特徵、平滑與 happy/angry 狀態；
    # 它不會改變既有 218 維 LSTM tensor，只提供 Excel 規則與 LLM metadata。
    expression_tracker = FacialExpressionTracker()
    logger.info("MediaPipe 視覺引擎初始化完成")
    
    # 支援通用 LLM_USE_REAL_API，也保留舊 GEMINI_USE_REAL_API 設定名稱。
    real_api_setting = os.getenv("LLM_USE_REAL_API", os.getenv("GEMINI_USE_REAL_API", "0"))
    gemini_use_real_api = real_api_setting.strip().lower() in {
        "1", "true", "yes", "on"
    }

    history_writer = None
    try:
        history_path = os.path.join(app_base_dir, "gloss_history.txt")
        history_writer = AppendOnlyGlossHistory(history_path)
        print(f"[Gloss紀錄] 追加寫入：{history_path}")
    except Exception as exc:
        logger.exception("Gloss 歷史紀錄初始化失敗：%s", exc)
        print(f"⚠️ Gloss 歷史紀錄無法啟用：{exc}")

    text_to_gloss_converter = None
    try:
        text_to_gloss_converter = TextToGlossConverter(
            excel_path=resource_path("database.xlsx"),
            use_real_api=gemini_use_real_api,
        )
        print(f"[Text-to-Gloss] 已載入 {len(text_to_gloss_converter.gloss_vocabulary)} 個 Excel 詞彙")
    except Exception as exc:
        logger.exception("Text-to-Gloss 初始化失敗：%s", exc)
        print(f"⚠️ Text-to-Gloss 尚未啟用：{exc}")

    translator = TranslationWorker(
        api_key=api_key,
        use_real_api=gemini_use_real_api,
        text_to_gloss_converter=text_to_gloss_converter,
        history_writer=history_writer,
        candidate_merger=decision_fusion.merge_queue_confusable_candidates,
    )
    app.config["TRANSLATOR"] = translator

    def _verify_api():
        if not gemini_use_real_api:
            return
        import requests as _req
        key = os.getenv("GEMINI_API_KEY", "").strip()
        test_models = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-flash-latest"]
        print("\n🔍 [LLM 驗證] 正在確認可用模型...")
        for model_name in test_models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={key}"
            try:
                response = _req.post(url, json={"contents": [{"parts": [{"text": "hi"}]}], "generationConfig": {"maxOutputTokens": 5}}, timeout=8)
                if response.status_code == 200:
                    print(f"  ✅ [{model_name}] 可用")
                    break
                print(f"  ❌ [{model_name}] 狀態碼 {response.status_code}")
            except Exception as exc:
                print(f"  ❌ [{model_name}] 連線失敗: {exc}")
        print("🔍 [LLM 驗證] 完成\n")
    

    cap, camera_index, camera_backend = open_camera()
    if cap is None:
        message = (
            "無法開啟攝影機。請確認：1. Windows 相機權限已開啟；"
            "2. 沒有 Zoom/Teams/瀏覽器占用鏡頭；3. 裝置管理員看得到攝影機。"
        )
        print(f"🚨 {message}")
        logger.error(message)
        return
    threading.Thread(target=_verify_api, daemon=True).start()

    print(f"🟢 系統完全啟動成功！攝影機 index={camera_index}, backend={camera_backend}，請對準鏡頭並比劃手勢... (按 'q' 退出)")
    logger.info("系統啟動完成 camera_index=%s backend=%s", camera_index, camera_backend)

    frame_count = 0
    last_perf_log_time = time.time()
    last_perf_frame_count = 0
    
    # ⭐ 新增：詞彙緩衝管理變數
    last_word = None
    last_word_time = 0
    WORD_COOLDOWN = 1.5
    failed_frame_count = 0
    last_frame_id = 0
    last_new_frame_time = time.time()
    NO_FRAME_TIMEOUT = 5.0
    recognition_was_active = False

    capture_thread = threading.Thread(target=camera_capture_worker, args=(cap,), daemon=True)
    capture_thread.start()
    
    while True: 
        try:
            with raw_frame_lock:
                current_frame_id = raw_frame_id
                frame = raw_camera_frame.copy() if raw_camera_frame is not None else None
            if frame is None or current_frame_id == last_frame_id:
                if time.time() - last_new_frame_time > NO_FRAME_TIMEOUT:
                    logger.error("攝影機超過 %.0f 秒沒有新畫面，停止主迴圈", NO_FRAME_TIMEOUT)
                    break
                time.sleep(0.005)
                continue
            last_frame_id = current_frame_id
            last_new_frame_time = time.time()

            if not is_recognition_active:
                if recognition_was_active:
                    translator.check_and_translate(hands_present=False, force=True)
                    if not translator.word_buffer:
                        recognition_was_active = False
                if lstm_enabled:
                    sequence_buffer.clear()
                time.sleep(0.02)
                continue

            recognition_was_active = True
            frame_count += 1
            frame_start_time = time.perf_counter()
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame = np.ascontiguousarray(rgb_frame)
            
            img_h, img_w = frame.shape[:2]  # ⭐ 新增：取得影像尺寸
            
            rgb_frame.flags.writeable = False

            # ========================================
            # MediaPipe 偵測（先手部，再視需要跑 Pose/Face）
            # ========================================
            # Hands are the gate for the recognition pipeline. When no hand
            # is present, running Pose and Face Mesh cannot produce an LSTM
            # frame because tracking_ready would still be false.
            hand_results = hands.process(rgb_frame)
            hands_present = bool(
                hand_results and hand_results.multi_hand_landmarks
                and hand_results.multi_handedness
            )
            if hands_present:
                pose_results = pose.process(rgb_frame)
                face_results = face_mesh.process(rgb_frame)
            else:
                pose_results = None
                face_results = None
            rgb_frame.flags.writeable = True
            expression_snapshot = expression_tracker.update(face_results)

            # 畫骨架
            pose_present = bool(pose_results and pose_results.pose_landmarks)
            if pose_present:
                mp_drawing.draw_landmarks(frame, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            if hands_present:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            tracking_ready = bool(
                hands_present
                and pose_present
                and hand_results.multi_handedness
            )

            # ========================================
            # ⭐ A流：提取特徵（修改為回傳兩個值）
            # ========================================
            current_features, ai_tensor = a_stream_extractor.extract_features(
                pose_results, 
                hand_results, 
                face_results,  # ⭐ 新增
                img_w, 
                img_h
            )
            # 將新版表情追蹤結果併入同一份 feature dict，讓 B 流 Excel
            # 規則、畫面狀態與既有 TranslationWorker 都使用同一個穩定結果。
            expression_features = expression_tracker.as_rule_features()
            expression_features["face_smile_score_FACE"] = expression_snapshot["scores"].get("happy", 0.0)
            expression_features["face_angry_score_FACE"] = expression_snapshot["scores"].get("angry", 0.0)
            current_features.update(expression_features)
            # 表情只作為本次 Gloss 批次的輔助 metadata，不改動既有
            # A/B 流、融合器或 218 維 LSTM 輸入。
            translator.update_expression(current_features, active=hands_present)




            # ========================================
            # ⭐ A流：LSTM 預測（新增）
            # ========================================
            ai_result = None
            if lstm_enabled and tracking_ready:
                sequence_buffer.append(ai_tensor)
                
                if len(sequence_buffer) == SEQ_LEN:
                    sequence_array = np.asarray(sequence_buffer, dtype=np.float32)
                    x_in = torch.from_numpy(sequence_array).unsqueeze(0).to(device)
                    
                    with torch.inference_mode():
                        outputs = model(x_in)
                        probs = torch.softmax(outputs, dim=1)[0]
                        
                        TOP_K = 5
                        top_k_probs, top_k_indices = torch.topk(probs, TOP_K)
                        
                        ai_top_k_results = [
                            (idx2label[idx.item()], prob.item())
                            for idx, prob in zip(top_k_indices, top_k_probs)
                        ]
                        
                        if top_k_probs[0].item() > 0.65:
                            ai_result = (idx2label[top_k_indices[0].item()], top_k_probs[0].item())

                            # 檢查混淆詞：只在最高分已經過 0.65 門檻時才嘗試合併，
                            # 避免低信心的雜訊幀單純因為候選分數彼此接近，就繞過門檻產生看似篤定的合併結果。
                            confusable_candidates = []
                            for word, conf in ai_top_k_results:
                                if conf >= top_k_probs[0].item() * 0.85:
                                    if decision_fusion.get_confusable_words(word):
                                        confusable_candidates.append((word, conf))

                            if len(confusable_candidates) >= 2:
                                words = [w for w, c in confusable_candidates]
                                first_word = words[0]
                                group = decision_fusion.get_confusable_words(first_word)

                                same_group_words = [w for w in words if w in group]

                                if len(same_group_words) >= 2:
                                    merged_word = decision_fusion.merge_confusable_words(same_group_words)
                                    max_conf = max(c for w, c in confusable_candidates if w in same_group_words)
                                    ai_result = (merged_word, max_conf)
                                    print(f"🔀 偵測到混淆詞: {same_group_words} → {merged_word}")
            
            elif lstm_enabled:
                sequence_buffer.clear()

            # ========================================
            # ⭐ B流：邏輯判斷
            # ========================================
            if tracking_ready:
                logic_result = b_stream_matcher.evaluate_frame_with_confidence(current_features)
            else:
                b_stream_matcher.reset_transient_state()
                logic_result = None
            gesture_name = logic_result[0] if logic_result else None

            # ========================================
            # ⭐ 決策融合（新增）
            # ========================================
            final_word, source = decision_fusion.fuse(
                ai_result,
                logic_result,
                logic_kind=b_stream_matcher.last_match_kind,
            )
            final_confidence = decision_fusion.last_confidence
            
            # ========================================
            # ⭐ 詞彙緩衝區管理（新增）
            # ========================================
            current_time = time.time()
            
            if final_word:
                if final_word != last_word or (current_time - last_word_time) > WORD_COOLDOWN:
                    translator.add_word(final_word, raw_word=decision_fusion.last_raw_word)
                    with recognized_words_lock:
                        latest_recognized_words.append({
                            "word": final_word,
                            "source": source,
                            "confidence": final_confidence,
                        })
                    while True:
                        # 用保留 _A/_B/_N/_S 尾碼的 raw_word_buffer 比對，
                        # 這樣「要_N/要_S」「家_A/家_B」這類語意不同的變體才不會被互相蓋掉。
                        compound_match = compound_resolver.resolve_tail(translator.raw_word_buffer)
                        if not compound_match:
                            break
                        translator.replace_tail_words(
                            compound_match.consumed,
                            normalize_output_word(compound_match.output),
                            raw_word=compound_match.output,
                            now=current_time,
                        )
                        print(f"[複合詞] {'+'.join(compound_match.pattern)} -> {compound_match.output}")
                    merged_queue = decision_fusion.merge_queue_confusable_candidates(
                        translator.word_buffer
                    )
                    if merged_queue != translator.word_buffer:
                        translator.word_buffer = merged_queue
                        print(f"[翻譯雷達] 合併混淆候選: {translator.word_buffer}")
                    last_word = final_word
                    last_word_time = current_time
                    print(f"✅ 新增詞彙: {final_word} (來源: {source})")
                    logger.info(
                        "新增詞彙 word=%s source=%s confidence=%.3f ai=%s logic=%s",
                        final_word,
                        source,
                        final_confidence,
                        ai_result,
                        logic_result,
                    )

            if frame_count % 30 == 0:
                elapsed = max(1e-6, current_time - last_perf_log_time)
                fps = (frame_count - last_perf_frame_count) / elapsed
                frame_ms = (time.perf_counter() - frame_start_time) * 1000
                perf_logger.debug(
                    "fps=%.2f frame_ms=%.2f hands=%s ai=%s logic=%s final=%s confidence=%.3f b_candidates=%s b_suppressed=%s",
                    fps,
                    frame_ms,
                    hands_present,
                    ai_result,
                    logic_result,
                    final_word,
                    final_confidence,
                    b_stream_matcher.last_candidate_words,
                    b_stream_matcher.last_suppressed_words,
                )
                last_perf_log_time = current_time
                last_perf_frame_count = frame_count

            translator.check_and_translate(hands_present=hands_present)
            
            # ========================================
            # 畫面顯示
            # ========================================
            hand_status = "Unknown"
            if current_features.get('is_open_HAND'): hand_status = "OPEN (Flat)"
            elif current_features.get('is_index_pointing_HAND'): hand_status = "POINTING"
            elif current_features.get('is_L_shape_HAND'): hand_status = "L-SHAPE"
            elif current_features.get('is_fist_HAND'): hand_status = "FIST"

            cv2.putText(frame, f"State: {hand_status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            expression_state = current_features.get('expression_state_FACE', 'unknown')
            expression_confidence = float(current_features.get('expression_confidence_FACE', 0.0) or 0.0)
            cv2.putText(
                frame,
                f"Expression: {expression_state} {expression_confidence:.2f}",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 180, 0),
                2,
            )
            
            # ⭐ 新增：顯示融合來源
            if source:
                color_map = {
                    "BOTH": (0, 255, 0),
                    "SYNONYM": (100, 200, 255),
                    "CONFUSABLE": (255, 100, 100),
                    "UNCERTAIN": (255, 200, 0),
                    "LOGIC": (200, 200, 200),
                    "AI": (200, 200, 200)
                }
                source_color = color_map.get(source, (150, 150, 150))
                cv2.putText(frame, f"Source: {source} {final_confidence:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, source_color, 2)
            
            cv2.rectangle(frame, (0, 400), (640, 480), (0, 0, 0), -1)
            
            if translator.is_translating:
                display_text = "AI 翻譯中..."
                text_color = (0, 255, 255) 
            elif translator.final_sentence:
                display_text = translator.final_sentence
                text_color = (50, 255, 50) 
            else:
                display_text = f"收集單字：{' '.join(translator.word_buffer)}"
                text_color = (255, 255, 255) 

            frame = put_chinese_text(frame, display_text, (20, 410), text_color=text_color, font_size=36)

            # 不建立 Gesture Recognition Core 視窗；影像只透過 Flask /video_feed
            # 提供給網頁，避免 OpenCV 視窗遮住螢幕擷取畫面。

        except Exception as e:
            error_details = traceback.format_exc()
            print("🚨 發生錯誤，錯誤訊息已直接輸出到主控台")
            print(error_details)
            logger.exception("主迴圈發生錯誤")
            time.sleep(5)
            break

    # 釋放攝影機與 MediaPipe 資源，避免程式結束後仍占用鏡頭或保留
    # MediaPipe 的底層圖形/推論資源。這只會在主迴圈結束時執行，
    # 不會改變每一幀的偵測與辨識流程。
    cap.release()
    for processor_name, processor in (
        ("pose", pose),
        ("hands", hands),
        ("face_mesh", face_mesh),
    ):
        try:
            processor.close()
            logger.info("MediaPipe %s 資源已釋放", processor_name)
        except Exception:
            # 清理階段不應覆蓋主迴圈原本的結果；若某個 processor
            # 已由 MediaPipe 自行釋放，記錄後繼續清理其他資源即可。
            logger.exception("MediaPipe %s 資源釋放失敗", processor_name)
    # 未建立 OpenCV 視窗，不呼叫 destroyAllWindows，避免影響使用者其他視窗。

# ==========================================
# Flask 路由與網頁串流 API（由 main.py 搬入）
# ==========================================
def generate_mjpeg_stream():
    global latest_frame
    while True:
        with frame_lock:
            if latest_frame is None:
                time.sleep(0.03)
                continue
            ok, buffer = cv2.imencode('.jpg', latest_frame)
            if not ok:
                continue
            frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)

@app.route('/video_feed')
def video_feed():
    return Response(generate_mjpeg_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/live-word', methods=['GET'])
def get_live_word():
    global latest_recognized_word, latest_recognized_words
    with recognized_words_lock:
        words = list(latest_recognized_words)
        latest_recognized_words.clear()
    word = words[-1].get('word', '') if words else latest_recognized_word
    latest_recognized_word = ''
    return jsonify({'word': word, 'words': words})

@app.route('/api/live-sentence', methods=['GET'])
def get_live_sentence():
    global latest_llm_sentence, llm_status
    sentence = latest_llm_sentence
    current_status = llm_status
    gloss_sequence = []
    playback_gloss_sequence = []
    result_source = ''
    translator = app.config.get('TRANSLATOR')
    candidate_list = translator.get_sentence_candidates() if translator is not None else []
    selected_index = translator.selected_sentence_index if translator is not None else None
    selection_required = len(candidate_list) > 1 and selected_index is None
    visible_candidates = candidate_list if selection_required else []
    if selection_required:
        # The first provider result is provisional. Do not let the browser
        # display, play, or record it before the user chooses an option.
        sentence = ''
    if sentence and translator is not None:
        with translator._stage2_lock:
            stage2_result = translator.last_stage2_result or {}
            result_source = str(stage2_result.get('source', ''))
            if result_source.startswith('camera_stage1'):
                gloss_sequence = list(stage2_result.get('gloss_sequence') or [])
                playback_gloss_sequence = list(stage2_result.get('playback_gloss_sequence') or gloss_sequence)
            elif translator.last_stage1_sentence == sentence:
                result_source = 'camera_stage1_offline'
                gloss_sequence = list(translator.last_camera_gloss_sequence or [])
                playback_gloss_sequence = list(gloss_sequence)
    if sentence:
        if not selection_required:
            latest_llm_sentence = ''
    if current_status == 'done':
        llm_status = 'idle'
    return jsonify({
        'status': current_status,
        'sentence': sentence,
        'source': result_source,
        'gloss_sequence': gloss_sequence,
        'playback_gloss_sequence': playback_gloss_sequence,
        'sentence_candidates': visible_candidates,
        'selected_sentence_index': selected_index,
        'selection_required': selection_required,
        'stage2_status': (translator.stage2_status if translator is not None else 'unavailable'),
        'stage2_in_progress': bool(translator and translator.stage2_in_progress),
    })

@app.route('/api/select-sentence-candidate', methods=['POST'])
def select_sentence_candidate_api():
    data = request.get_json(silent=True) or {}
    translator = app.config.get('TRANSLATOR')
    if translator is None:
        return jsonify({'error': '翻譯模組尚未就緒'}), 503
    try:
        sentence = translator.select_sentence_candidate(data.get('index'))
    except (TypeError, ValueError, IndexError) as exc:
        return jsonify({'error': str(exc)}), 400
    return jsonify({
        'sentence': sentence,
        'sentence_candidates': translator.get_sentence_candidates(),
        'selected_sentence_index': translator.selected_sentence_index,
        'status': 'pending',
    })

@app.route('/api/toggle-camera', methods=['POST'])
def toggle_camera():
    global is_camera_active
    data = request.get_json(silent=True) or {}
    is_camera_active = bool(data.get('active', False))
    return jsonify({'status': 'ok', 'active': is_camera_active})

@app.route('/api/toggle-recognition', methods=['POST'])
def toggle_recognition():
    global is_recognition_active
    data = request.get_json(silent=True) or {}
    was_active = is_recognition_active
    is_recognition_active = bool(data.get('active', False))
    translator = app.config.get('TRANSLATOR')
    if data.get('reset_session'):
        # A newly opened recognition page must not inherit provisional
        # candidates, buffered Glosses, or late callbacks from the previous
        # page session.
        if translator is not None:
            translator.reset_pending_recognition()
        with recognized_words_lock:
            latest_recognized_words.clear()
    if is_recognition_active and not was_active:
        with recognized_words_lock:
            latest_recognized_words.clear()
    return jsonify({
        'status': 'ok',
        'active': is_recognition_active,
        'llm_in_progress': bool(translator and translator.is_translating),
        'stage2_in_progress': bool(translator and translator.stage2_in_progress),
    })

@app.route('/api/transcribe', methods=['POST'])
def transcribe_audio():
    if 'audio' not in request.files:
        return jsonify({'error': '未收到音訊檔案'}), 400
    groq_api_key = os.getenv('GROQ_API_KEY', '').strip()
    if not groq_api_key:
        return jsonify({'error': '未設定 GROQ_API_KEY'}), 500
    temp_path = os.path.join(os.path.dirname(__file__), 'temp_recording.webm')
    request.files['audio'].save(temp_path)
    try:
        with open(temp_path, 'rb') as audio_handle:
            response = requests.post(
                'https://api.groq.com/openai/v1/audio/transcriptions',
                headers={'Authorization': f'Bearer {groq_api_key}'},
                files={'file': ('recording.webm', audio_handle, 'audio/webm')},
                data={'model': 'whisper-large-v3', 'language': 'zh'},
                timeout=15,
            )
        if response.status_code == 200:
            return jsonify({'text': response.json().get('text', '').strip()})
        return jsonify({'error': f'Groq API Error: {response.status_code}'}), 500
    except Exception as exc:
        return jsonify({'error': str(exc)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.route('/api/text-to-gloss', methods=['POST'])
def text_to_gloss_api():
    data = request.get_json(silent=True) or {}
    sentence = str(data.get('text', '')).strip()
    if not sentence:
        return jsonify({'error': '沒有收到文字'}), 400
    translator = app.config.get('TRANSLATOR')
    if translator is None or translator.text_to_gloss_converter is None:
        return jsonify({'error': '手語轉換模組尚未就緒'}), 503
    result = translator.convert_text_sync(sentence, source=data.get('source', 'text'))
    if result is None:
        return jsonify({'error': '已被較新的輸入取代', 'superseded': True}), 409
    if result.get('error'):
        return jsonify({'error': result['error']}), 502
    return jsonify({
        'sentence': result.get('sentence') or sentence,
        'gloss_sequence': result.get('gloss_sequence', []),
        'gloss_text': result.get('gloss_text', ''),
        'unsupported_words': result.get('unsupported_words', []),
    })

def run_scripted_sequence(sentence_text, gesture_duration_sec=5.0):
    global is_recognition_active, latest_llm_sentence, llm_status
    is_recognition_active = False
    llm_status = 'translating'
    time.sleep(gesture_duration_sec)
    latest_llm_sentence = str(sentence_text)
    llm_status = 'done'
    is_recognition_active = True

@app.route('/api/trigger-sequence', methods=['POST'])
def trigger_sequence():
    data = request.get_json(silent=True) or {}
    text = data.get('text', '你好')
    duration = float(data.get('duration', 5.0))
    threading.Thread(target=run_scripted_sequence, args=(text, duration), daemon=True).start()
    return jsonify({'status': 'triggered', 'target_text': text, 'duration': duration})

if __name__ == "__main__":
    flask_thread = threading.Thread(
        target=lambda: app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False),
        daemon=True,
    )
    flask_thread.start()
    print("🚀 [Flask Server] 已於背景啟動：http://127.0.0.1:5000")
    main()
