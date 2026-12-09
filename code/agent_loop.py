#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: agent_loop.py
Author: Miku
Date: 2026-11-24
Description: 最小可运行的 agent loop（OpenAI 兼容接口）



- **待完善（12/7 动，按优先级）**：
  1. `spawn_agent` 缺 `role` 参数——子 agent 的 system prompt 与主 agent 相同，三视角归因做不出来。改法：`spawn_agent(task, role="")` 透传到 `agent_loop`，拼进系统提示第二段
  2. 子 agent 手里有 `write_file`——超时后后台子 agent 仍在跑，可能与主 agent 同时改 `每日进展.md`。改法：spawn 出的子 agent 只给只读工具
  3. 子 agent 返回无长度上限——直接进主 agent 的 messages，几轮就撑爆上下文。改法：同 `run_bash` 截到 4000 字符
  4. 同一轮里普通工具被 spawn 阻塞：`agent_loop.py:101-124`，serial 工具在 spawn 全部完成之后才跑
  5. `step` 闭包：超时后后台线程打印的 `step` 是后来的值，日志串号（不影响功能）
  6. `main.py` 丢了 `sys.argv`，12/3 的 heartbeat 入口要加回来
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from itertools import count
from pathlib import Path
from context import truncate_tool
from compress import maybe_compress
from skill import list_skills
from typing import Any
from llm import MODEL, get_client
from tools import TOOL_FUNCS, TOOLS, tool
from openai.types.chat import ChatCompletionMessageFunctionToolCall
from stream import request_stream


# Windows 控制台默认 GBK，中文输出会乱码
for _s in (sys.stdout, sys.stderr):
    _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

MAX_STEPS = 15  # 防止模型无限调工具
MAX_WORKERS = 4  # 子 agent 并发上限
SPAWN_TIMEOUT = 300  # 一批子 agent 的整体等待上限（秒）

PROFILE_PATH = Path(__file__).resolve().parent.parent / "memory" / "profile.md"


def _load_profile() -> str:
    """读取用户画像；文件缺失时直接抛错"""
    return PROFILE_PATH.read_text(encoding="utf-8-sig").strip()


SYSTEM_PROMPT = (
    "你是我的私人求职备战助手。\n\n"
    "以下是我的用户画像，非必要时不要主动复述。\n\n"
    f"{_load_profile()}\n\n"
    "你拥有以下技能：\n"
    f"{list_skills()}\n"
    "当任务匹配某个技能时，必须先调用 load_skill_body 读取其正文，再开始执行。"
)


# ── agent loop 本体 ────────────────────────────────────────────────────────

def agent_loop(messages: list[Any], allow_spawn: bool, agent_name: str) -> str:
    client = get_client()

    # 按allow_spawn划分tools是否包含spawn_agent()
    tools = list(TOOLS)  # 基础可用工具；不加list是引用，加了是拷贝
    if not allow_spawn:
        tools = [t for t in TOOLS if t['function']['name'] != 'spawn_agent']
    # 细节：防一种特殊情形：subagent的工具列表虽然没有spawn_agent()，但LLM仍可能幻觉调用未暴露给它的spawn_agent()
    allowed_names = {t['function']['name'] for t in tools}

    def run_tool(tc: ChatCompletionMessageFunctionToolCall) -> str:
        name = tc.function.name
        if name not in allowed_names:
            return f"工具 {name} 在当前 agent 不可用"
        try:
            args = json.loads(tc.function.arguments or "{}")  # 细节：LLM 可能输出坏 JSON
        except json.JSONDecodeError as e:
            result = (f"工具 {name} 的参数不是合法 JSON（{e}），请按工具 schema 重新给出参数")
        else:
            try:
                print(f"[{agent_name} step {step}] 调用工具 {name}({args})")  # 区分主子agent
                result = TOOL_FUNCS[name](**args)  # 细节：工具也可能报JSONDecodeError，要跟上面的参数解析分开！！
            except Exception as e:
                result = f"工具执行失败: {e}"
        print(f"[{agent_name} step {step}] 结果: {result[:200]}")
        return result

    # 注意二者单位，前者是token个数，后者是消息的条数(message下标)    
    usage_token = 0  # 上次请求的真实上下文 token 数（usage.total_tokens）
    covered = 0  # usage_token 覆盖到 messages 的哪一条（即message中的精确token的条数，只要不压缩会随着message一直涨）

    for step in range(1, MAX_STEPS + 1):
        # 判断当前上下文用量，是否需要压缩
        if maybe_compress(client, MODEL, messages, usage_token, covered,
                          f"{agent_name} step {step}"):
            usage_token = covered = 0  # 压缩后原锚点重置

        # 核心：流式请求
        result = request_stream(client, MODEL, messages, tools)
        content, tool_calls, usage = result

        # 没有工具调用：纯文本回答，写回后直接结束
        if not tool_calls:
            messages.append({"role": "assistant", "content": content})
            return content  # 非用于打屏，而是subagent返回结果

        # 有工具调用：assistant 消息里必须带 tool_calls，下游才能继续执行
        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": [tc.model_dump() for tc in tool_calls], # pydantic对象转dict
        })
        # 无tokenizer时的token计数方法： usage + tool结果按字符粗略估计
        if usage:  # 流式下 usage 来自最后一片 chunk
            # print(f"[{agent_name} step {step}] token 实际 {usage.prompt_tokens}")  # 估算值在 compress.py 里算
            usage_token = usage.total_tokens  # 含本轮tool_calls 函数名和参数 JSON ！！
            covered = len(messages)  # usage精准计数涵盖到本轮tool_calls，后续tool结果的tokens需按字符粗略估计

        # 分桶汇总spawn_agent请求和其余请求
        spawn_calls: list[ChatCompletionMessageFunctionToolCall] = []  
        serial_calls: list[ChatCompletionMessageFunctionToolCall] = []
        for tc in tool_calls:
            if tc.type != "function":  # 只处理普通函数调用，忽略 custom tool
                continue
            name = tc.function.name
            if name == 'spawn_agent':
                spawn_calls.append(tc)
            else:
                serial_calls.append(tc)

        # 收集所有工具结果，最后由主线程统一写回（防止subagent返回答案顺序与LLM调用工具顺序不一致）
        results: dict[str, str] = {}
        # spawn_agent并行
        if spawn_calls:
            ex = ThreadPoolExecutor(max_workers=MAX_WORKERS)
            try:
                futures = {
                    tc.id: ex.submit(run_tool, tc)
                    for tc in spawn_calls
                }
                # 细节：整批子任务共用一个截止时间，避免主 agent 无限等待
                done, _ = wait(futures.values(), timeout=SPAWN_TIMEOUT)
                for tc_id, fut in futures.items():
                    if fut not in done:
                        results[tc_id] = f"子任务超时（>{SPAWN_TIMEOUT}s），已放弃等待"
                        continue
                    try:
                        results[tc_id] = fut.result()
                    except Exception as e:  # run_tool 兜不住时，别让整个 loop 崩掉
                        results[tc_id] = f"子任务异常: {e}"
            finally:
                # wait=False：Python 线程无法强杀，已启动的子 agent 只能在后台跑完剩余步骤
                # 所以这个超时解决的只是主 agent 被卡住的问题，已经启动的子 agent 那部分 token 和时间省不掉。
                ex.shutdown(wait=False, cancel_futures=True)
        # 其余工具保持原顺序串行
        for tc in serial_calls:
            results[tc.id] = run_tool(tc)

        # 并发完成顺序不确定，统一按模型声明 tool_calls 的顺序写回 【对应 stream.py 里的 sorted(merged.items())】
        for tc in tool_calls:
            if tc.id in results:
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": truncate_tool(results[tc.id])})  # 截断工具输出，防止单工具结果撑爆上下文

    err_msg = "已达到agent loop最大步数，回复中止。"
    messages.append({"role": "assistant", "content": err_msg})
    print(err_msg)  # main 不再打印返回值，这里自己显示
    return err_msg


# 并发 spawn 时给每个子 agent 一个唯一编号，便于日志区分
_spawn_ids = count(1)


# @tool 在模块 import 时就已经把 spawn_agent 的 schema 追加进 TOOLS,
# 后续subagent过滤工具集中的spawn_agent()时，是从TOOLS中剔除它而不是再加一遍
@tool("把一段自包含的子任务交给独立 subagent 执行，返回它的最终回答。"
      "subagent 看不到当前对话，task 必须写清楚全部背景")
def spawn_agent(task: str) -> str:
    """派发子任务到独立 subagent

    Args:
        task: 完整、自包含的任务描述
    """
    name = f"subagent-{next(_spawn_ids)}"
    print(f"[{name}] 开始: {task}")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    res = agent_loop(messages = messages, allow_spawn = False, agent_name = name)
    print(f"[{name}] 结束")
    return res