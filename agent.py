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
    def __init__(
        self,
        tools: List[Callable],
        model: str | None,
        project_directory: str,
        base_url: str | None = None,
    ):
        self.tools = {func.__name__: func for func in tools}
        self.model = model or ReActAgent.get_model_name()
        self.project_directory = project_directory
        self.base_url = base_url or ReActAgent.get_base_url()
        self.client = OpenAI(
            base_url=self.base_url,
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
                    "Your output format is invalid. Use one of:\n"
                    "1) <thought>...</thought> + <action>...</action>\n"
                    "2) <thought>...</thought> + <final_answer>...</final_answer>\n"
                    "Do not output other text."
                )
                messages.append({"role": "system", "content": fix_msg})
                format_error_count += 1
                if format_error_count >= 3:
                    return "Model output format failed 3 times. Task aborted."
                continue

            action = action_match.group(1).strip()

            if action == last_action:
                repeat += 1
            else:
                repeat = 0
                last_action = action
            if repeat >= 2:
                return "Detected repeated action (possible loop). Task aborted."

            try:
                tool_name, args, kwargs = self.parse_action(action)
            except Exception as e:
                tool_error_count += 1
                observation = (
                    f"Tool call parse error: {e}\n"
                    "Please output a valid callable expression, e.g.:\n"
                    '1) write_to_file("index.html", "<!DOCTYPE html>...")\n'
                    '2) write_files({"index.html": "...", "style.css": "..."})'
                )
                print(f"\n\n[Observation] {observation}")
                messages.append({"role": "assistant", "content": f"<observation>{observation}</observation>"})
                if tool_error_count >= 5:
                    return "Tool call parse failed 5 times. Task aborted."
                continue

            printable_args = [repr(a)[:120] for a in args]
            printable_kwargs = [f"{k}={repr(v)[:120]}" for k, v in kwargs.items()]
            print(f"\n\n[Action] {tool_name}({', '.join(printable_args + printable_kwargs)})")

            should_continue = input("\n\nContinue? (Y/N) ") if tool_name == "run_terminal_command" else "y"
            if should_continue.lower() != "y":
                print("\n\nOperation canceled.")
                return "Operation canceled by user."

            try:
                if tool_name not in self.tools:
                    raise KeyError(f"Unknown tool: {tool_name}")

                tool_func = self.tools[tool_name]
                sig = inspect.signature(tool_func)
                if "project_directory" in sig.parameters and "project_directory" not in kwargs:
                    kwargs["project_directory"] = self.project_directory
                observation = tool_func(*args, **kwargs)
            except Exception as e:
                observation = self._format_tool_error(tool_name, e, args, kwargs)
                tool_error_count += 1

            if tool_error_count >= 5:
                return "Tool execution failed 5 times. Task aborted."

            print(f"\n\n[Observation] {observation}")
            messages.append({"role": "assistant", "content": f"<observation>{observation}</observation>"})

        return "Reached max steps. Task may be incomplete (loop/format instability)."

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
            raise ValueError("Missing DASHSCOPE_API_KEY. Please configure it in .env.")
        return api_key

    @staticmethod
    def get_base_url() -> str:
        load_dotenv()
        return os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    @staticmethod
    def get_model_name() -> str:
        load_dotenv()
        return os.getenv("DASHSCOPE_MODEL", "qwen-max")

    def call_model(self, messages):
        print("\n\nRequesting model, please wait...")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        content = response.choices[0].message.content
        messages.append({"role": "assistant", "content": content})
        return content

    def parse_action(self, code_str: str) -> Tuple[str, List[Any], Dict[str, Any]]:
        """
        Supports:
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
                f"Action is not a valid call expression ({e.msg}, line {e.lineno}, col {e.offset})."
            ) from e

        if not isinstance(tree.body, ast.Call):
            raise ValueError('Action must be a function call, e.g. write_to_file("a.txt", "content")')
        if not isinstance(tree.body.func, ast.Name):
            raise ValueError("Only direct tool function names are supported (no attribute calls).")

        func_name = tree.body.func.id
        args = [self._parse_ast_arg(a, call_expr) for a in tree.body.args]
        kwargs: Dict[str, Any] = {}

        for kw in tree.body.keywords:
            if kw.arg is None:
                raise ValueError("**kwargs is not supported. Please pass explicit keyword args.")
            kwargs[kw.arg] = self._parse_ast_arg(kw.value, call_expr)

        return func_name, args, kwargs

    @staticmethod
    def _extract_first_call(code_str: str) -> str:
        match = re.search(r"[A-Za-z_]\w*\s*\(", code_str)
        if not match:
            raise ValueError(f"No function call found: {code_str[:200]}")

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

        raise ValueError("No matching ')' found. The action may be truncated.")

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

        # Keep Windows absolute paths raw (e.g. D:\foo\bar), so \t/\n are not misread.
        if re.match(r"^[A-Za-z]:\\", inner):
            return inner

        inner = inner.replace('\\"', '"').replace("\\'", "'")
        inner = inner.replace("\\n", "\n").replace("\\t", "\t")
        inner = inner.replace("\\r", "\r").replace("\\\\", "\\")
        return inner

    @staticmethod
    def _format_tool_error(tool_name: str, err: Exception, args: List[Any], kwargs: Dict[str, Any]) -> str:
        err_text = str(err)
        lines = [f"Tool execution error: {err_text}"]

        if tool_name == "write_files":
            lines.append("Expected: files={path: content} or write_files({...})")
            lines.append('Example: write_files({"index.html": "...", "style.css": "..."})')
            if args:
                lines.append(f"First arg type: {type(args[0]).__name__}")
        elif tool_name == "write_to_file":
            lines.append("Expected: write_to_file(file_path, content)")
            lines.append('Example: write_to_file("index.html", "<html>...</html>")')
        elif "unexpected keyword argument" in err_text:
            lines.append("Parameter mismatch detected. Check if content was mistakenly passed as key=value.")

        if kwargs:
            lines.append(f"Current kwargs: {kwargs}")
        return "\n".join(lines)

    @staticmethod
    def get_operating_system_name():
        os_map = {"Darwin": "macOS", "Windows": "Windows", "Linux": "Linux"}
        return os_map.get(platform.system(), "Unknown")


def read_file(file_path, project_directory=None):
    """Read file content."""
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path must be a non-empty string.")

    normalized = os.path.normpath(file_path)
    if project_directory and not os.path.isabs(normalized):
        normalized = os.path.join(project_directory, normalized)

    with open(normalized, "r", encoding="utf-8") as f:
        return f.read()


def write_to_file(file_path, content, project_directory=None):
    """Write content to a file (under project_directory by default)."""
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path must be a non-empty string.")

    if project_directory:
        file_path = os.path.join(project_directory, file_path)

    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(str(content).replace("\\n", "\n"))
    return f"Write success: {file_path}"


def write_files(files=None, project_directory=None, **kwargs):
    """
    Batch-write files:
      - write_files({"a.txt":"...", "b.txt":"..."})
      - write_files(files={"a.txt":"...", "b.txt":"..."})
    """
    if files is None and "files" in kwargs:
        files = kwargs["files"]

    if files is None:
        raise ValueError("Missing files parameter. Please pass a dict: {path: content}.")

    if isinstance(files, str):
        s = files.strip()
        if s.startswith("files="):
            s = s[len("files=") :].strip()

        lb = s.find("{")
        rb = s.rfind("}")
        if lb != -1 and rb != -1 and rb > lb:
            s = s[lb : rb + 1]

        s = s.replace("\r\n", "\\n").replace("\n", "\\n")

        try:
            files = ast.literal_eval(s)
        except Exception as e:
            raise ValueError("files is not a valid dict (or dict string). Check quotes and braces.") from e

    if not isinstance(files, dict):
        raise ValueError(f"files must be a dict, got {type(files).__name__}.")
    if not files:
        raise ValueError("files cannot be an empty dict.")

    results = []
    for path, content in files.items():
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"File path must be a non-empty string, got key={path!r}")

        full_path = os.path.join(project_directory, path) if project_directory else path
        os.makedirs(os.path.dirname(full_path) or ".", exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(str(content).replace("\\n", "\n"))
        results.append(f"{full_path}: write success")
    return "\n".join(results)


def run_terminal_command(command):
    """Run a terminal command."""
    import subprocess

    run_result = subprocess.run(command, shell=True, capture_output=True, text=True)
    return "Execution success" if run_result.returncode == 0 else (run_result.stderr or run_result.stdout)


@click.command()
@click.argument("project_directory", type=click.Path(exists=True, file_okay=False, dir_okay=True))
def main(project_directory):
    project_dir = os.path.abspath(project_directory)

    tools = [read_file, write_to_file, write_files, run_terminal_command]
    agent = ReActAgent(tools=tools, model=None, project_directory=project_dir)

    task = input("请输入任务：")
    final_answer = agent.run(task)
    print(f"\n\n[Final Answer] {final_answer}")


if __name__ == "__main__":
    main()
