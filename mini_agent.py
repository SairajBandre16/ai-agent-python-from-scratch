from pathlib import Path

from ollama import chat


def list_files(folder: str) -> str:
    """List the files in a folder with their size in bytes.

    Args:
        folder: The folder to list, for example logs
    """
    files = [p for p in Path(folder).rglob("*") if p.is_file()]
    return "\n".join(f"{p}  {p.stat().st_size} bytes" for p in files)


def read_file(path: str) -> str:
    """Return the text of a file.

    Args:
        path: The file to read, for example config/settings.toml
    """
    return Path(path).read_text()


TOOLS = {"list_files": list_files, "read_file": read_file}
messages = [
    {"role": "system", "content": "Never guess a value a tool can return: call the tool."},
    {"role": "user", "content": "Which port does pgbouncer listen on? The configs are in config."},
]

for step in range(8):  # hard limit: a confused model can't loop forever
    response = chat(model="qwen3:4b-instruct-2507", messages=messages,
                    tools=list(TOOLS.values()), options={"temperature": 0})
    messages.append(response.message)
    if not response.message.tool_calls:  # no tool call means a final answer
        print(response.message.content)
        break
    for call in response.message.tool_calls:
        print(f"step {step}: {call.function.name}({call.function.arguments})")
        result = TOOLS[call.function.name](**call.function.arguments)
        messages.append({"role": "tool", "tool_name": call.function.name, "content": result})
