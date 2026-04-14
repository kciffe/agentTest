import ast
import inspect
import os
import platform
import re
import warnings
from string import Template
from typing import Any, Callable, Dict, List, Tuple

import click
from dotenv import load_dotenv
from openai import OpenAI

from prompt_template import react_system_prompt_template


class ReActAgent:
    def __init__(self, tools: List[Callable], model: str, project_directory: str):
        self.tools = {func.__name__: func for func in tools}
        self.model = model
        self.project_directory = project_directory
        self.client = OpenAI(
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key=ReActAgent.get_api_key(),
        )

    def run(self, user_input: str):
        messages = [
            {"role": "system", "content": self.render_system_prompt(react_system_prompt_template)},
            {"role": "user", "content": f"<question>{user_input}</question>"},
        ]

        max_steps = 20
        last_action = None
        repeat = 0
        format_error_count = 0
        tool_error_count = 0

        for _ in range(max_steps):
            content = self.call_model(messages)

            thought_match = re.search(r"<thought>(.*?)</thought>", content, re.DOTALL)
            if thought_match:
                thought = thought_match.group(1)
                print(f"\n\n[Thought] {thought}")

            if "<final_answer>" in content:
                final_answer = re.search(r"<final_answer>(.*?)</final_answer>", content, re.DOTALL)
                return final_answer.group(1) if final_answer else ""

            action_match = re.search(r"<action>(.*?)</action>", content, re.DOTALL)
            if not action_match:
                fix_msg = (
                    "你刚才输出格式不符合要求。请严格只输出两个标签之一："
                    "1) <thought>...</thought> + <action>...</action>；"
                    "2) <thought>...</thought> + <final_answer>...</final_answer>。"
                    "不要输出其它文本。"
                )
                messages.append({"role": "system", "content": fix_msg})
                format_error_count += 1
                if format_error_count >= 3:
                    return "模型连续 3 次未按格式输出，任务中止。"
                continue

            action = action_match.group(1).strip()

            if action == last_action:
                repeat += 1
            else:
                repeat = 0
                last_action = action
            if repeat >= 2:
                return "检测到重复 action（疑似循环），任务已中止。"

            try:
                tool_name, args, kwargs = self.parse_action(action)
            except Exception as e:
                tool_error_count += 1
                observation = (
                    f"工具调用解析错误：{e}\n"
                    "请输出完整且可执行的函数调用，例如：\n"
                    '1) write_to_file("index.html", "<!DOCTYPE html>...")\n'
                    '2) write_files({"index.html": "...", "style.css": "..."})'
                )
                print(f"\n\n[Observation] {observation}")
                messages.append({"role": "assistant", "content": f"<observation>{observation}</observation>"})
                if tool_error_count >= 5:
                    return "工具调用解析连续失败 5 次，任务中止。"
                continue

            printable_args = [repr(a)[:120] for a in args]
            printable_kwargs = [f"{k}={repr(v)[:120]}" for k, v in kwargs.items()]
            print(f"\n\n[Action] {tool_name}({', '.join(printable_args + printable_kwargs)})")

            should_continue = input("\n\n是否继续？（Y/N）") if tool_name == "run_terminal_command" else "y"
            if should_continue.lower() != "y":
                print("\n\n操作已取消。")
                return "操作被用户取消。"

            try:
                if tool_name not in self.tools:
                    raise KeyError(f"不存在的工具：{tool_name}")

                tool_func = self.tools[tool_name]
                sig = inspect.signature(tool_func)
                if "project_directory" in sig.parameters and "project_directory" not in kwargs:
                    kwargs["project_directory"] = self.project_directory
                observation = tool_func(*args, **kwargs)
            except Exception as e:
                observation = self._format_tool_error(tool_name, e, args, kwargs)
                tool_error_count += 1

            if tool_error_count >= 5:
                return "工具执行连续失败 5 次，任务中止。"

            print(f"\n\n[Observation] {observation}")
            messages.append({"role": "assistant", "content": f"<observation>{observation}</observation>"})

        return "达到最大步骤限制，任务可能未完成（疑似循环或格式不稳定）。"

    def get_tool_list(self) -> str:
        tool_descriptions = []
        for func in self.tools.values():
            name = func.__name__
            signature = str(inspect.signature(func))
            doc = inspect.getdoc(func)
            tool_descriptions.append(f"- {name}{signature}: {doc}")
        return "\n".join(tool_descriptions)

    def render_system_prompt(self, system_prompt_template: str) -> str:
        tool_list = self.get_tool_list()
        file_list = ", ".join(
            os.path.abspath(os.path.join(self.project_directory, f))
            for f in os.listdir(self.project_directory)
        )
        return Template(system_prompt_template).substitute(
            operating_system=self.get_operating_system_name(),
            tool_list=tool_list,
            file_list=file_list,
        )

    @staticmethod
    def get_api_key() -> str:
        load_dotenv()
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("未找到 DASHSCOPE_API_KEY 环境变量，请在 .env 文件中配置。")
        return api_key

    def call_model(self, messages):
        print("\n\n正在请求模型，请稍等...")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        content = response.choices[0].message.content
        messages.append({"role": "assistant", "content": content})
        return content

    def parse_action(self, code_str: str) -> Tuple[str, List[Any], Dict[str, Any]]:
        """
        支持：
          - tool("a", 1, True)
          - tool(arg1="a", n=1)
          - tool("a", n=1)
        """
        code_str = code_str.strip()
        call_expr = self._extract_first_call(code_str)

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=SyntaxWarning, message="invalid escape sequence.*")
                tree = ast.parse(call_expr, mode="eval")
        except SyntaxError as e:
            raise ValueError(
                f"action 不是合法函数调用，可能是引号/括号不完整（{e.msg}，line {e.lineno}, col {e.offset}）。"
            ) from e

        if not isinstance(tree.body, ast.Call):
            raise ValueError("action 必须是函数调用表达式，例如 write_to_file(\"a.txt\", \"内容\")。")
        if not isinstance(tree.body.func, ast.Name):
            raise ValueError("action 仅支持直接调用工具函数名，不支持属性调用。")

        func_name = tree.body.func.id
        args = [self._parse_ast_arg(a, call_expr) for a in tree.body.args]
        kwargs: Dict[str, Any] = {}

        for kw in tree.body.keywords:
            if kw.arg is None:
                raise ValueError("暂不支持 **kwargs 形式，请改为显式参数。")
            kwargs[kw.arg] = self._parse_ast_arg(kw.value, call_expr)

        return func_name, args, kwargs

    @staticmethod
    def _extract_first_call(code_str: str) -> str:
        match = re.search(r"[A-Za-z_]\w*\s*\(", code_str)
        if not match:
            raise ValueError(f"未识别到函数调用：{code_str[:200]}")

        start = match.start()
        i = match.end() - 1
        depth = 0
        in_str = False
        quote = ""
        escape = False

        while i < len(code_str):
            ch = code_str[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    in_str = False
            else:
                if ch in ("'", '"'):
                    in_str = True
                    quote = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        return code_str[start : i + 1]
            i += 1

        raise ValueError("未找到匹配的右括号，action 可能被截断。")

    @staticmethod
    def _parse_ast_arg(node: ast.AST, src: str) -> Any:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            segment = ast.get_source_segment(src, node)
            parsed = ReActAgent._parse_string_literal(segment)
            if parsed is not None:
                return parsed
            return node.value

        try:
            return ast.literal_eval(node)
        except Exception:
            segment = ast.get_source_segment(src, node)
            return segment if segment is not None else str(node)

    @staticmethod
    def _parse_string_literal(segment: str | None) -> str | None:
        if not segment:
            return None
        if len(segment) < 2 or segment[0] not in ("'", '"') or segment[-1] != segment[0]:
            return None
        inner = segment[1:-1]

        # Windows 绝对路径（如 D:\foo\bar）保留反斜杠原样，避免 \t/\n 被误转义。
        if re.match(r"^[A-Za-z]:\\", inner):
            return inner

        inner = inner.replace('\\"', '"').replace("\\'", "'")
        inner = inner.replace("\\n", "\n").replace("\\t", "\t")
        inner = inner.replace("\\r", "\r").replace("\\\\", "\\")
        return inner

    @staticmethod
    def _format_tool_error(tool_name: str, err: Exception, args: List[Any], kwargs: Dict[str, Any]) -> str:
        err_text = str(err)
        lines = [f"工具执行错误：{err_text}"]

        if tool_name == "write_files":
            lines.append("write_files 期望参数格式：files={path: content} 或 write_files({...})。")
            lines.append("示例：write_files({\"index.html\": \"...\", \"style.css\": \"...\"})")
            if args:
                lines.append(f"当前第一个参数类型：{type(args[0]).__name__}")
        elif tool_name == "write_to_file":
            lines.append("write_to_file 期望参数格式：write_to_file(file_path, content)。")
            lines.append("示例：write_to_file(\"index.html\", \"<html>...</html>\")")
        elif "unexpected keyword argument" in err_text:
            lines.append("检测到参数名不匹配，请检查是否把内容误写成了 key=value 形式。")

        if kwargs:
            lines.append(f"当前 kwargs: {kwargs}")
        return "\n".join(lines)

    @staticmethod
    def get_operating_system_name():
        os_map = {"Darwin": "macOS", "Windows": "Windows", "Linux": "Linux"}
        return os_map.get(platform.system(), "Unknown")


def read_file(file_path, project_directory=None):
    """用于读取文件内容。"""
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path 必须是非空字符串。")

    normalized = os.path.normpath(file_path)
    if project_directory and not os.path.isabs(normalized):
        normalized = os.path.join(project_directory, normalized)

    with open(normalized, "r", encoding="utf-8") as f:
        return f.read()


def write_to_file(file_path, content, project_directory=None):
    """将内容写入文件（默认写到 project_directory 下）。"""
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path 必须是非空字符串。")

    if project_directory:
        file_path = os.path.join(project_directory, file_path)

    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(str(content).replace("\\n", "\n"))
    return f"写入成功: {file_path}"


def write_files(files=None, project_directory=None, **kwargs):
    """
    批量写入多个文件：
      - write_files({"a.txt":"...", "b.txt":"..."})
      - write_files(files={"a.txt":"...", "b.txt":"..."})
    """
    if files is None and "files" in kwargs:
        files = kwargs["files"]

    if files is None:
        raise ValueError("缺少 files 参数。请传入 dict：{path: content}。")

    if isinstance(files, str):
        s = files.strip()
        if s.startswith("files="):
            s = s[len("files="):].strip()

        lb = s.find("{")
        rb = s.rfind("}")
        if lb != -1 and rb != -1 and rb > lb:
            s = s[lb : rb + 1]

        s = s.replace("\r\n", "\\n").replace("\n", "\\n")

        try:
            files = ast.literal_eval(s)
        except Exception as e:
            raise ValueError(
                "files 参数不是合法 dict（或 dict 字符串），请检查引号和大括号是否完整。"
            ) from e

    if not isinstance(files, dict):
        raise ValueError(f"files 必须是 dict，当前类型为 {type(files).__name__}。")
    if not files:
        raise ValueError("files 不能为空 dict，请至少传入一个文件。")

    results = []
    for path, content in files.items():
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"文件路径必须是非空字符串，当前 key={path!r}")

        full_path = os.path.join(project_directory, path) if project_directory else path
        os.makedirs(os.path.dirname(full_path) or ".", exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(str(content).replace("\\n", "\n"))
        results.append(f"{full_path}: 写入成功")
    return "\n".join(results)


def run_terminal_command(command):
    """用于执行终端命令。"""
    import subprocess

    run_result = subprocess.run(command, shell=True, capture_output=True, text=True)
    return "执行成功" if run_result.returncode == 0 else (run_result.stderr or run_result.stdout)


@click.command()
@click.argument("project_directory", type=click.Path(exists=True, file_okay=False, dir_okay=True))
def main(project_directory):
    project_dir = os.path.abspath(project_directory)

    tools = [read_file, write_to_file, write_files, run_terminal_command]
    agent = ReActAgent(tools=tools, model="qwen-max", project_directory=project_dir)

    task = input("请输入任务：")
    final_answer = agent.run(task)
    print(f"\n\n[Final Answer] {final_answer}")


if __name__ == "__main__":
    main()
