'''将现有消息和工具定义转换为无服务端会话依赖的 Responses 请求。'''

from typing import Any


def responses_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    '''保留图像顺序、工具调用关联以及上一轮的加密推理条目。'''

    items = []
    for message in messages:
        role = message["role"]
        if role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": message["tool_call_id"],
                "output": message["content"],
            })
            continue
        if role == "assistant" and message.get("_responses_output"):
            items.extend(message["_responses_output"])
            continue
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "text":
                    parts.append({"type": "input_text", "text": part["text"]})
                elif part["type"] == "image_url":
                    image = part["image_url"]
                    parts.append({
                        "type": "input_image",
                        "image_url": image["url"],
                        "detail": image.get("detail", "auto"),
                    })
                else:
                    raise ValueError(f"Unsupported Responses content: {part['type']}")
            content = parts
        if content:
            items.append({"role": role, "content": content})
        for call in message.get("tool_calls", []):
            function = call["function"]
            items.append({
                "type": "function_call",
                "call_id": call["id"],
                "name": function["name"],
                "arguments": function["arguments"],
            })
    return items


def responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    '''将 Chat 的嵌套函数定义展平，保留原有严格校验设置。'''

    converted = []
    for tool in tools:
        if tool["type"] != "function":
            raise ValueError("Only function tools are supported")
        function = dict(tool["function"])
        function.setdefault("strict", False)
        converted.append({"type": "function", **function})
    return converted


def responses_tool_choice(choice: Any) -> Any:
    '''将指定函数的选择格式转换为 Responses 格式，字符串保持原样。'''

    if isinstance(choice, dict) and choice.get("type") == "function":
        return {"type": "function", "name": choice["function"]["name"]}
    return choice
