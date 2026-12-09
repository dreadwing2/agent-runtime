#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: context.py
Author: Miku
Date: 2026-11-29
Description: 上下文的 token 计数与工具结果截断（纯计算，不涉及压缩策略）

- token计数的两种路线：
  A： 配了词表 → 所有 messages 本地编码求和
  - 唯一没算的是聊天模板和 tools schema 的包装开销，1M 窗口下可忽略
  B: 没配 → usage.total_tokens精确值 + 本轮工具返回结果按字符粗估
  - usage.prompt_tokens：上轮system + 全部历史 + 模板 + schema
  - usage.completion_tokens：模型生成的 assistant 消息（含 tool_calls 参数）
  - usage.total_tokens: 上述二者相加（只剩本轮工具返回的结果没被统计）
"""

import json
import os
from pathlib import Path

# from tokenizers import Tokenizer

TOOL_MAX_CHARS = 30000  # 单条工具结果字符上限（中英文混合约 1-3 万 token）

# # token计数路线A
# _tokenizer_path = os.environ.get(
#     "TOKENIZER_PATH",
#     str(Path(__file__).parent / "tokenizer" / "deepseek-v4-flash_tokenizer.json"))
# _tok = Tokenizer.from_file(_tokenizer_path) if Path(_tokenizer_path).exists() else None


def _rough(text: str) -> int:
    """
    通用估算：中日韩 0.6 token/字，英文数字 0.25，空白 0.1，其余符号 1.0
    deepseek: 中文0.6，英文0.3
    """
    n = 0.0
    for ch in text:
        if ('一' <= ch <= '鿿'      # 中日韩表意文字
                or '　' <= ch <= '〿'   # 中文标点
                or '＀' <= ch <= '￯'):  # 全角字符
            n += 0.6
        elif ch.isascii() and ch.isalnum():
            n += 0.25
        elif ch.isspace():
            n += 0.1
        else:
            n += 1.0
    return int(n)


def count_tokens(messages: list[dict], usage_token: int = 0) -> int:
    """统计 token 数"""
    # 路线 A：tokenizer全量编码 messages中的 content+tool_calls
    # 注意不是直接把message传给tokenizer()，因为这样会把 JSON 的字段名和括号也算进去，但模型实际收到的不是这个 JSON
    # total = 0
    # for m in messages:
    #     text = m.get("content") or ""
    #     if m.get("tool_calls"):
    #         text += json.dumps(m["tool_calls"], ensure_ascii=False)
    #     total += len(_tok.encode(text).ids) if _tok else _rough(text)
    # return total

    # 路线 B（本项目采用）：usage 锚定的历史 + 只估算新增消息
    total = usage_token
    for m in messages:
        text = m.get("content") or ""
        if m.get("tool_calls"):
            text += json.dumps(m["tool_calls"], ensure_ascii=False)
        total += _rough(text)
    return total


def truncate_tool(text: str) -> str:
    """单条工具结果超过 TOOL_MAX_CHARS 时，头尾各保留一半，中间标注已截断"""
    if len(text) <= TOOL_MAX_CHARS:
        return text
    half = TOOL_MAX_CHARS // 2
    return (text[:half] + f"\n\n…（中间 {len(text) - TOOL_MAX_CHARS} 字符已截断）…\n\n"
            + text[-half:])
