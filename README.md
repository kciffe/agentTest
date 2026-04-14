# Qiuck Start
## 运行前说明：
以下文件必须修改
- `DASHSCOPE_API_KEY`：必填
- `DASHSCOPE_BASE_URL`：可选，不填则使用默认值
- `DASHSCOPE_MODEL`：可选，不填则使用 `qwen-max`


## 运行

命令格式：

```bash
python agent.py <project_directory>
```

示例：

```bash
python agent.py test
```

启动后输入任务，例如：

```text
用HTML,CSS,JS实现一个贪吃蛇游戏
```

***


# ReAct Agent（Python）

一个基于 ReAct（Thought -> Action -> Observation -> Final Answer）流程的轻量 AI Agent Demo。

它通过大模型生成工具调用，再在本地执行工具函数，适合做“让模型读写文件、执行命令”的实验项目。

## 功能

- ReAct 循环执行：`thought -> action -> observation -> final_answer`
- 支持工具调用解析（位置参数 + 关键字参数）
- 支持 Windows 路径解析（避免 `\t`、`\n` 被误转义）
- 工具错误提示增强（便于定位参数问题）
- 配置项环境变量化（`API Key / Base URL / Model`）

## 项目结构

- `agent.py`：主程序与工具实现
- `prompt_template.py`：系统提示词模板
- `.env.example`：环境变量示例
- `test/`：示例输出目录（如贪吃蛇 HTML/CSS/JS）

## 环境要求

- Python 3.10+
- 依赖：
  - `openai`
  - `python-dotenv`
  - `click`
