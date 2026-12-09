#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: compress.py
Description: 上下文压缩的全部策略：该不该压 -> 切哪儿 -> 摘要 -> 接回 messages
"""

from typing import Any

from context import count_tokens
from summarize import summarize

# ── 压缩策略参数 ──────────────────────────────────────────────────────────
CONTEXT_LIMIT = 1_000_000  # deepseek 上下文窗口
TRIGGER_RATIO = 0.8        # 超过 80% 触发压缩
KEEP_RATIO = 0.1           # 压缩时保留区占窗口比例 (不可很高，否则压缩后用户每次带着大量历史问答，费用过高)
LOOKBACK_RATIO = 0.02      # 为对齐 user 边界，在保留区之外额外回退的比例（相对保留区）
KEEP_TOKENS = CONTEXT_LIMIT * KEEP_RATIO  # 保留区 token 数，1M 窗口下为 10 万
LOOKBACK_TOKENS = KEEP_TOKENS * LOOKBACK_RATIO  # 回退上限 token 数，10 万下为 2000
SUMMARY_MARK = "[历史摘要]\n"  # 摘要消息的固定前缀，用于跨轮识别上一版摘要


def find_split(messages: list[dict]) -> int:
    """
    找压缩切分点：message[0]即system要单独保留，messages[1:split] 送去摘要，messages[split:] 原文保留
    system （message[0]）不可压缩！其是配置，不是历史，并且其不随时间增长，压它没有收益
    压完后 messages[:] = [system, 摘要] + 保留区
    """
    cut = 1  # 压缩切分点所处的message消息下标; 兜底值1：切在system之后

    # 1. 倒序逐条累计message，直至保留区填满
    acc = 0
    # 细节下方i最小取到1，取不到0，表示system(message[0]要保留！不可作为切分点)
    for i in range(len(messages)-1, 0, -1):
        acc += count_tokens([messages[i]])
        if acc >= KEEP_TOKENS:
            cut = i
            break

    # 2. 从 cut 往前找最近的 user，user 是天然的分轮边界；
    #    回退过远就放弃，防止为对齐边界吃掉过多保留预算
    split = cut  # 为寻找user而微调切分点所处的message下标
    back = 0
    for j in range(cut - 1, 0, -1):  # 同样保证message[0]不会被视作切分点
        if messages[j]["role"] == "user":
            split = j
            break
        back += count_tokens([messages[j]])
        if back > LOOKBACK_TOKENS:
            break

    # 3. 没找到 user 时按消息边界切，但不能拆散 assistant(tool_calls) 和它的 tool 结果
    if split == cut:
        while split > 1 and messages[split]["role"] == "tool":
            split -= 1  # 注意是msg[1:split)送去压缩，msg[split:]保留；split本条是留在保留区的

    return split if split > 1 else 0  # 返回0表示未找到合理切分点，eg:
    # messages = [system, user(贴了一篇 85 万 token 的长文档), assistant, assistant...]
    # 触发压缩时，尾部累计从末尾一路倒推到下标 1 才够 10 万，cut = 1；第 2 步回退也没人可找，split = 1


def maybe_compress(client: Any, model: str, messages: list[Any],
                   usage_token: int, covered: int,
                   log_prefix: str) -> bool:
    """上下文用量超过阈值就压缩，否则什么都不做

    Args:
        usage_token: 上次请求的真实上下文 token 数（usage.total_tokens）
        covered: usage_token 覆盖到 messages 的哪一条
        log_prefix: 打印前缀，如 "main step 2"

    Returns:
        压缩过返回 True（调用方需把 usage_token / covered 归零）；
        未压缩则返回 False（未超阈值 / 无可切分点 / 摘要失败）
    """
    est = count_tokens(messages[covered:], usage_token)
    if est > CONTEXT_LIMIT * TRIGGER_RATIO:
        split_idx = find_split(messages)
        # 压缩前夕必须探明是纯chunk还是prev+chunk !!
        prev, start = "", 1
        if (messages[1].get("content") or "").startswith(SUMMARY_MARK):
            prev = messages[1]["content"][len(SUMMARY_MARK):]  # prev是message[1]
            start = 2  # chunk从message[2]开始
        if split_idx > start:  # 切分点必须位于chunk起始点后
            summary = summarize(client, model, messages[start:split_idx], prev)  # prev和chunk分开传入，防止LLM一视同仁压缩
            if summary:  # 摘要可能失败，返回空串，则跳过本次压缩，原 messages 照常发
                # 重点：摘要接回（role=user、内容以“[历史摘要]\n”开头）=>压缩后：system+摘要+保留区
                # 细节：这里万不可写 messages=……（函数能通过引用去改对象的内容（append、[:] =、[0] =），因为改的是对象；但无法让调用方的名字改指向）
                messages[:] = [messages[0],
                               {"role": "user", "content": SUMMARY_MARK + summary}] + messages[split_idx:]
                print(f"[{log_prefix}] 上下文已使用: {est} token，"
                      f"已将 msg[{start}:{split_idx}] 压成摘要")
                # 压缩后原锚点覆盖的消息已被删掉，调用方负责归零；
                # 正常情况下本轮请求回来会被 usage 刷新，若没带 usage 则保持 0/0，下一轮对全量消息粗估（偏保守但正确）
                return True
    return False
