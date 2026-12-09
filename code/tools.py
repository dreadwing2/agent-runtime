#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: tools.py
Author: Miku
Date: 2026-11-24
Description: agent 可调用的工具集。加工具只需写函数 + @tool 装饰器，
             schema 由函数签名和 docstring 自动生成。
"""

import inspect
import subprocess
import typing
from pathlib import Path
from typing import Any, Callable, Literal

# 注册表：@tool 装饰过的函数自动进到这里，main.py 直接用这两个
TOOL_FUNCS: dict[str, Callable[..., str]] = {}
# 用宽松类型标注：openai 的 TypedDict 联合类型过严，手写 dict 会被 Pylance 报错
TOOLS: list[Any] = []

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _doc_args(doc: str | None) -> dict[str, str]:
    """从 Google 风格 docstring 的 Args: 段提取「参数名 -> 描述」"""
    descs: dict[str, str] = {}
    in_args = False
    for line in (doc or "").splitlines():
        s = line.strip()
        if s == "Args:":
            in_args = True
        elif in_args and ":" in s:
            name, desc = s.split(":", 1)
            descs[name.strip()] = desc.strip()
        elif in_args and s:
            break  # Args: 段结束
    return descs


def tool(desc: str):
    """把下面的函数注册成工具：参数 schema 取自签名、类型标注和 docstring"""
    def deco(fn: Callable[..., str]) -> Callable[..., str]:
        hints = typing.get_type_hints(fn)  # 「参数名 → 类型对象」的字典
        descs = _doc_args(fn.__doc__)  # 参数描述
        props: dict[str, Any] = {}  # 装每个参数的 schema
        required: list[str] = []
        for name, param in inspect.signature(fn).parameters.items():  # 遍历函数签名
            hint = hints.get(name, str)  # 取这个参数的类型
            # 类型转json类型
            if typing.get_origin(hint) is Literal:  # 参数类型是否是Literal(限定选择)
                prop: dict[str, Any] = {"type": "string",
                                        "enum": list(typing.get_args(hint))}
            else:
                prop = {"type": _JSON_TYPES.get(hint, "string")}
            prop["description"] = descs.get(name, "")
            props[name] = prop
            if param.default is inspect.Parameter.empty:
                required.append(name)

        TOOLS.append({"type": "function",
                      "function": {"name": fn.__name__,
                                   "description": desc,
                                   "parameters": {"type": "object",
                                                  "properties": props,
                                                  "required": required}}})
        TOOL_FUNCS[fn.__name__] = fn
        return fn
    return deco


# 项目根目录，读/写路径和 bash 的工作目录都以它为基准
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# write_file 只允许写入这些目录，防止模型改坏其他文件
ALLOWED_WRITE_DIRS = [PROJECT_ROOT / "计划进度"]


# ── 工具实现 ──────────────────────────────────────────────────────────────

@tool("读取整个本地文本文件，相对路径按项目根目录解析")
def read_file(path: str) -> str:
    """读取整个文本文件

    Args:
        path: 文件路径，相对路径按项目根目录解析
    """
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p.read_text(encoding="utf-8")


@tool("把文本保存到本地文件。默认追加到末尾，mode=overwrite 才会覆盖原内容。"
      "只能写入 计划进度 目录下的文件")
def write_file(path: str, content: str,
               mode: Literal["append", "overwrite"] = "append") -> str:
    """写入文本文件

    Args:
        path: 文件路径
        content: 要写入的文本内容
        mode: append 追加（默认）；overwrite 覆盖整个文件，覆盖前自动备份 .bak
    """
    p = Path(path).resolve()
    allowed = [d.resolve() for d in ALLOWED_WRITE_DIRS]
    if not any(p.is_relative_to(d) for d in allowed):
        raise PermissionError(
            f"写入被拒绝: {p} 不在白名单内，只允许写入 "
            + "、".join(str(d) for d in allowed))

    p.parent.mkdir(parents=True, exist_ok=True)
    if mode == "overwrite":
        # 覆盖前先备份一份 .bak：模型输出不完整时还能找回上一版
        if p.exists():
            p.with_suffix(p.suffix + ".bak").write_text(
                p.read_text(encoding="utf-8"), encoding="utf-8")
        p.write_text(content, encoding="utf-8")
        return f"已覆盖写入 {p}（{len(content)} 字符）"

    # 原文件只要有内容，自动加个换行，避免新内容和旧内容粘在一行
    prefix = "\n" if p.exists() and p.stat().st_size > 0 else ""
    with p.open("a", encoding="utf-8") as f:
        f.write(prefix + content.rstrip("\n") + "\n")
    return f"已追加到 {p}（{len(content)} 字符）"


# ── bash ──────────────────────────────────────────────────────────────────

# git bash 的路径：Windows 下走 cmd 就没有 ls/grep，所以写死 git bash。
GIT_BASH = r"F:\software\Git\Git\usr\bin\bash.exe"


@tool("在项目根目录执行一条 shell 命令，返回退出码和输出")
def run_bash(command: str) -> str:
    """执行 shell 命令

    Args:
        command: 要执行的命令，如 ls -la
    """
    
    try:
        proc = subprocess.run(
            [GIT_BASH, "-c", command],  # 1.设置shell: 选 git bash(也可以是cmd)
            cwd=PROJECT_ROOT,  # 固定项目根目录，模型不能借 cd 跑到别处
            capture_output=True,
            timeout=30)
    except subprocess.TimeoutExpired:        
        return f"命令超时（>30 秒）已被杀掉: {command}"  # 细节：处理超时
    
    # 2.设置编码，尤其对于中文乱码；stderr 拼在 stdout 后面一起交给模型
    out = (proc.stdout + proc.stderr).decode("utf-8", errors="replace")
    if len(out) > 8000:  # 工具输出过长，则头尾各 4000
        out = out[:4000] + "\n...(中间省略)...\n" + out[-4000:]
    return f"{out}\n[exit code: {proc.returncode}]"
