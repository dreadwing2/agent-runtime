#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: stream.py
Description: 一次完整的流式请求：发请求 -> 逐片消费 -> 打屏 + 产出结构化结果
"""

import os
import sys
from typing import Any, NamedTuple

from openai.types.chat import ChatCompletionMessageFunctionToolCall
from openai.types.chat.chat_completion_message_function_tool_call import Function

# Windows 控制台默认不解析 ANSI 转义序列，执行一次空命令即可开启 VT 处理
if os.name == "nt":
    os.system("")

# 输出被重定向到文件时不要颜色码，免得污染日志
_USE_COLOR = sys.stdout.isatty()  # 是真实终端(TTY)则开启彩色打印
_GRAY = "\033[90m" if _USE_COLOR else ""   # 思考过程 ; ANSI颜色码
_CYAN = "\033[36m" if _USE_COLOR else ""   # 回答标签
_RESET = "\033[0m" if _USE_COLOR else ""
_DIVIDER = "─" * 60


class StreamResult(NamedTuple):
    content: str
    tool_calls: list[ChatCompletionMessageFunctionToolCall]
    usage: Any  # CompletionUsage | None


def request_stream(client: Any, model: str, messages: list[Any],
                   tools: list[Any], max_tokens: int = 8192) -> StreamResult:
    """发一次流式请求，边打印边收集，返回正文、工具调用和 usage"""
    stream = client.chat.completions.create(
        model=model, messages=messages, tools=tools, tool_choice="auto",
        # 推理模型思考过程也占 token，默认大小会被思考占满，导致正文未输出就被截断
        max_tokens=max_tokens, stream=True,
        stream_options={"include_usage": True})

    content_parts: list[str] = []  # 收集每一小段正文
    tool_fragments: list[Any] = []  # 收集工具调用碎片，稍后按 index 拼装
    reasoning_started = False      # [思考] 标签只打一次
    answer_started = False         # [回答] 标签只打一次
    usage = None                   # 最后一片 chunk 才会带 usage
    # stream 是迭代器：每循环一次，取到一个 chunk（本次新增的一小段）
    for chunk in stream:
        if chunk.usage is not None:  # 有 usage 就记下（通常是最后一片）
            usage = chunk.usage
        if not chunk.choices:        # 标准 OpenAI 的纯 usage 片，没有正文 (仅当开启"include_usage"时才需要该判断)
            continue

        # 从 chunk 里取出"本次新增"的数据
        delta = chunk.choices[0].delta

        # 1.1 思考过程：独立字段，先于正文到达；只打印，不进 messages
        reasoning = getattr(delta, "reasoning_content", None)  # DeepSeek专有，非SDK 标准字段，故用getattr
        if reasoning:
            if not reasoning_started:
                print(f"\n{_GRAY}{_DIVIDER}\n[思考] ", end="", flush=True)
                reasoning_started = True
            print(reasoning, end="", flush=True)

        # 1.2 正文：要写回 messages 的内容
        if delta.content:
            if not answer_started:
                print(f"\n{_RESET}{_CYAN}{_DIVIDER}\n[回答] {_RESET}",
                      end="", flush=True)
                answer_started = True
            print(delta.content, end="", flush=True)  # 不换行；立刻打屏
            content_parts.append(delta.content)

        # 2.工具调用：流式下 id/name/arguments 分片到达，先原样收集
        for tc in (delta.tool_calls or []):
            tool_fragments.append(tc)

    # 流式输出结束：只要有打印过内容，就补一个换行并复位颜色
    if reasoning_started or answer_started:
        print(_RESET)

    # 1> 拼接正文文本
    content = "".join(content_parts)  # 拼成完整回答

    # 2>按 index 合并工具碎片：id/name 取第一片的，arguments 逐片累加
    merged: dict[int, dict[str, str]] = {}
    for frag in tool_fragments:
        item = merged.setdefault(  # 最初无key时走默认初始化；之后有key会直接跳过
            frag.index, {"id": "", "name": "", "arguments": ""})
        if frag.id:
            item["id"] = frag.id
        if frag.function and frag.function.name:
            item["name"] = frag.function.name
        if frag.function and frag.function.arguments:
            item["arguments"] += frag.function.arguments

    # 转成下游管线认识的通用类型（可按属性访问，也可 model_dump 写回 messages）
    tool_calls: list[ChatCompletionMessageFunctionToolCall] = [
        ChatCompletionMessageFunctionToolCall(
            id=item["id"], type="function",
            function=Function(name=item["name"],
                              arguments=item["arguments"]))
        for _, item in sorted(merged.items())  # 工具结果的写回顺序，强烈推荐与LLM的调用顺序一致。用index排序
    ]

    return StreamResult(content, tool_calls, usage)
