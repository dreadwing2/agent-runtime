#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: summarize.py
Author: Miku
Date: 2026-11-30
Description: 上下文压缩用的摘要调用

- 只负责把一段对话历史压成结构化摘要，不关心何时压、压完怎么替换 messages
- client 由调用方传入，本模块不 import llm，保持可单独测试
"""

from typing import Any


SUMMARY_SYSTEM_PROMPT = """你负责把冗长的对话历史压缩成结构化摘要。
你的输出会被当作后续对话的历史背景使用，漏写或写错会导致后续回答偏离事实。

规则：
1. 输入分两块：「已有摘要」和「新增对话」。已有摘要里的全部事实必须原样继承到输出，
   不得遗漏、不得改写。「已有摘要」为空则跳过这块。
2. 只写对话中出现过的事实。推测、补全、发挥一律禁止。
3. 对话中没说清或者存在冲突的地方，在该条后面标注「（未确认）」。
4. 保留具体信息，禁止写成「某些文件」「相关命令」这类泛指：
   - 文件路径、函数名、变量名照抄
   - 命令原样保留
   - 报错信息保留关键行
5. 已解决的临时问题可以合并成一句；长期有用的信息（约束、决策、未完成事项）不允许省略。

按以下槽位输出，没有内容的槽位写「无」：
## 用户目标
## 已确认约束
## 已改文件
## 关键决策
## 未解决问题
## 下一步"""

SUMMARY_MAX_TOKENS = 8192  # 摘要自身长度上限（仍要注意需要给思考类模型留出预留）


def summarize(client: Any, model: str, chunk: list[dict], prev: str = "") -> str:
    """
    把 chunk 压成摘要

    client: 复用主对话的 client
    model:  主对话的模型名（1M 窗口，压缩时整段原文放得下）
    chunk:  待压缩的消息，即 messages[1:split]，不含 system
    prev:   更早历史的摘要，首次压缩时为空（注意不是历史system）

    注意：prev和chunk，均来自经find_split()后的messages[1:split），不含system和保留区内容
    """
    # 1.message展平精简：
    # 原：{"role": "user", "content": "读一下 a.py"}
    # 现：user: 读一下 a.py
    # 原：{"role": "assistant", "content": "", 
    #            "tool_calls": [{"id": "call_1", "type": "function",
    #                            "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}}]},
    # 现：assistant: [调用工具] read_file({"path": "a.py"})
    # 原：{"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
    # 现：tool: print(1)
    lines = []
    for m in chunk:
        text = m.get("content") or ""
        if m.get("tool_calls"):
            calls = ", ".join(f"{tc['function']['name']}({tc['function']['arguments']})"
                              for tc in m["tool_calls"])  # eg.拼出：read_file({"path": "a.py"})
            text = f"[调用工具] {calls}\n{text}".strip()
        lines.append(f"{m['role']}: {text}")

    # 2.历史摘要、新增对话，必须分开传！防止LLM一视同仁地压缩！
    user_content = ""
    if prev:
        user_content += f"「已有摘要」\n{prev}\n\n"
    user_content += "「新增对话」\n" + "\n\n".join(lines)

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            max_tokens=SUMMARY_MAX_TOKENS,
        )
    except Exception as e:
        # 失败必须返回空串，不能返回错误信息：调用方用 if summary 判真值，
        # 返回诸如“摘要失败”之类的提示，会被当成有效摘要，把整段历史替换成一条错误提示
        print(f"[摘要] 调用失败，跳过本次压缩: {e}")
        return ""
    return resp.choices[0].message.content or ""
