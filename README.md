# Agent Runtime

一个不依赖 LangChain / LlamaIndex 的本地 Agent 运行时，约 860 行 Python 从零实现。以每日求职学习流程为真实负载，持续自用。

## 核心能力

- **Agent Loop**：OpenAI 兼容 Function Calling，ReAct 风格多步循环；参数 JSON 解析失败与工具执行异常分层回填，单次工具失败不终止整轮。
- **工具系统**：`@tool` 装饰器注册，schema 由函数签名、类型标注与 docstring 自动生成（`Literal` 自动转 enum），新增工具只需写函数。
- **技能系统**：`skills/<name>/SKILL.md`，YAML frontmatter 声明名称与触发场景；启动时清单注入 system prompt，命中后按名加载正文并注册为工具。
- **子 Agent**：`spawn_agent` 作为普通工具暴露；线程池并行派发，整批共享 300 s 截止，结果按 `tool_call_id` 统一写回。
- **上下文压缩**：`usage` 精确计数 + 工具结果字符粗估；超 80% 触发、一次性压至 50%（滞回）；切点对齐最近的 user 消息，保证 `assistant(tool_calls)` 与 `tool` 成对；保留最近 10% 原文，其余滚动摘要、跨轮递归继承。
- **流式输出**：`stream=True`，`tool_call` 碎片按 index 合并，推理与正文分离打印，usage 从末片读取。
- **安全边界**：写文件限定白名单目录、覆盖前自动备份 `.bak`；bash 固定工作目录、30 s 超时、输出头尾截断。

## 架构

```
main.py            REPL 入口，异常/中断时回滚本轮消息
└── agent_loop.py  多步循环、工具调度、子 Agent 派发
    ├── stream.py      流式解析与 tool_call 碎片合并
    ├── tools.py       @tool 注册表、文件与 bash 工具
    ├── skill.py       SKILL.md 扫描与按需加载
    ├── compress.py    用量判断、滑动窗口 + 滚动摘要
    ├── summarize.py   分层摘要生成
    └── context.py     工具结果统一截断
```

## 目录

```
code/       核心实现（约 860 行）
skills/     技能目录
memory/     用户画像（本地，已 gitignore）
leetcode/、八股/、计划进度/   学习数据（本地，已 gitignore）
```

## 运行

需要 Python 3.10+。

```bash
pip install openai python-dotenv pyyaml
```

在项目根目录或 `code/` 下创建 `.env`：

```
OPENAI_BASE_URL=...
OPENAI_API_KEY=...
MODEL=...
```

创建 `memory/profile.md`（一段用户画像，启动时注入 system prompt），然后：

```bash
cd code
python main.py
```

## 设计取舍

不用现成 Agent 框架，是因为上下文压缩的切分点、`tool_calls` 与 `tool` 的严格配对、流式碎片的合并顺序都需要精确控制，而框架里这些是黑盒。项目刻意保持小体量，每个模块只解决一个问题。

## 验证

- 枚举 404 种 `tool` 消息边界切分点，`tool_calls` 与 `tool` 配对零拆散。
- 长对话 26 条消息压缩至 8 条后，模型仍能答出压缩前全部文件名。
