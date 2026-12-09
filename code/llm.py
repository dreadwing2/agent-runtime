#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: llm.py
Author: Miku
Date: 2026-11-24
Description: LLM 配置读取与 client 创建（OpenAI 兼容接口）
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

# 从本文件所在目录逐层向上找 .env，把键值读进 os.environ
load_dotenv()

# 缺少任何一项就明确报错，而不是等到调用 API 时抛 KeyError / 401
_missing = [k for k in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "MODEL")
            if not os.environ.get(k)]
if _missing:
    raise SystemExit(
        f"缺少环境变量: {', '.join(_missing)}\n"
        "请在 .env 中配置（项目根目录或 code/ 下均可），"
        "或设置系统环境变量后重新打开终端")

BASE_URL = os.environ["OPENAI_BASE_URL"]
MODEL = os.environ["MODEL"]


def get_client() -> OpenAI:
    """需要时再创建 client，import 本模块不会建立连接"""
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=BASE_URL)
