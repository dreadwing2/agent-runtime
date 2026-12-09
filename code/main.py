#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: main.py
Author: Miku
Date: 2026-11-26
Description: 文件描述
"""


from agent_loop import SYSTEM_PROMPT, agent_loop



def main():
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    while True:
        snapshot = list(messages)  # 细节：压缩会把 messages 改短。失败回滚时需要借助先前的快照
        try:
            q = input("> ").strip()
        except (KeyboardInterrupt, EOFError):  # （ctrl+c；输入流结束->Ctrl+Z或Ctrl+D）(均针对用户提问时，中断或结束对话)
            print("\n[已退出]")
            break
        if not q:  # 细节：用户直接输入一个纯回车，打回！不要白白调用一次LLM
            continue
        messages.append({"role": "user", "content": q})        
        try:  # 细节：可能偶遇api超时/断网
            agent_loop(messages, True, 'main')  # 流式输出在 agent_loop 内部打印
        except KeyboardInterrupt:  # 细节：区别上文，这里是用户在等待LLM回复时可能中断对话
            messages = snapshot
            print("\n[已中断]")
        except Exception as e:
            messages = snapshot   # 细节：回滚本轮，删除半吊子回复
            print(f"[出错] {e}")


if __name__ == "__main__":
    main()