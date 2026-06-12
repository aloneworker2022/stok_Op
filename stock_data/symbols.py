"""台股代號處理工具。

台股代號慣例：
- 上市（TWSE）：Yahoo Finance 後綴 .TW，例如 2330.TW
- 上櫃（TPEx）：Yahoo Finance 後綴 .TWO，例如 5483.TWO
"""

from __future__ import annotations


def normalize_symbol(symbol: str) -> str:
    """把使用者輸入的代號統一成純數字代號（去掉 .TW / .TWO 後綴）。"""
    symbol = symbol.strip().upper()
    for suffix in (".TWO", ".TW"):
        if symbol.endswith(suffix):
            return symbol[: -len(suffix)]
    return symbol


def to_yahoo_symbol(symbol: str, market: str = "twse") -> str:
    """轉成 Yahoo Finance 代號。

    market: "twse"（上市）→ .TW；"tpex"（上櫃）→ .TWO
    若輸入已帶後綴則原樣保留。
    """
    raw = symbol.strip().upper()
    if raw.endswith(".TW") or raw.endswith(".TWO"):
        return raw
    suffix = ".TWO" if market.lower() == "tpex" else ".TW"
    return f"{normalize_symbol(raw)}{suffix}"
