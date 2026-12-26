import logging
import sys


def setup_logging(*_args, **_kwargs) -> None:
    """
    Configure console-only logging.
    The app no longer writes logs to disk.
    """
    root = logging.getLogger()
    # 終端機只顯示可供使用者判斷系統狀態的 INFO 以上訊息。
    # DEBUG 內容（尤其是高頻影像處理細節）不放到一般執行畫面。
    root.setLevel(logging.INFO)
    root.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    performance_logger = logging.getLogger("performance")
    # FPS/frame_ms 等效能統計會每幾十幀產生一次，對一般操作沒有幫助，
    # 因此不在終端機輸出。需要效能分析時可在此改回 logging.INFO。
    performance_logger.setLevel(logging.WARNING)
    performance_logger.propagate = False
    performance_logger.handlers.clear()

    # 融合器的重複診斷由 main.py 的「新增詞彙」訊息取代，避免同一結果重複輸出。
    logging.getLogger("fusion").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a standard logger."""
    return logging.getLogger(name)
