# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import atexit
import base64
import json
import os
import threading
import traceback
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

import httpx
from openai import OpenAI

from .responses_adapter import responses_input, responses_tool_choice, responses_tools

_REAL_OPENAI = OpenAI
_CLIENT_CACHE_LOCK = threading.Lock()
_CLIENT_CACHE: Dict[tuple[Any, int, Optional[str], Optional[str]], Any] = {}


def close_cached_clients() -> None:
    '''关闭并清空当前进程内缓存的 OpenAI 客户端。'''

    with _CLIENT_CACHE_LOCK:
        clients = list(_CLIENT_CACHE.values())
        _CLIENT_CACHE.clear()
    for client in clients:
        close = getattr(client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


atexit.register(close_cached_clients)


def _get_openai_client(api_key: Optional[str], server_url: Optional[str]) -> Any:
    '''按进程与端点复用 OpenAI 客户端，真实客户端默认强制 IPv4 并复用连接池。'''

    cache_key = (OpenAI, os.getpid(), server_url, api_key)
    with _CLIENT_CACHE_LOCK:
        cached = _CLIENT_CACHE.get(cache_key)
        if cached is not None:
            return cached
        if OpenAI is _REAL_OPENAI:
            http_client = httpx.Client(
                transport=httpx.HTTPTransport(local_address="0.0.0.0"),
                timeout=httpx.Timeout(600.0, connect=15.0),
            )
            client = OpenAI(
                api_key=api_key,
                base_url=server_url,
                http_client=http_client,
            )
        else:
            client = OpenAI(api_key=api_key, base_url=server_url)
        _CLIENT_CACHE[cache_key] = client
        return client


@dataclass(frozen=True)
class FunctionToolCall:
    '''保存一个规范化后的原生 function tool call。'''

    id: str
    name: str
    arguments: str

    def as_dict(self) -> Dict[str, Any]:
        '''转换为可追加到 assistant history 的消息字段。'''

        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class LLMResponse:
    '''统一表示一次 LLM 返回的文本、原生工具调用与完整原始响应。'''

    content: Optional[str]
    tool_calls: tuple[FunctionToolCall, ...] = ()
    response_items: tuple[Dict[str, Any], ...] = ()
    raw_response: Optional[Dict[str, Any]] = None

    def as_assistant_message(self) -> Dict[str, Any]:
        '''转换为 OpenAI-compatible assistant history 消息。'''

        message: Dict[str, Any] = {
            "role": "assistant",
            "content": self.content,
        }
        if self.tool_calls:
            message["tool_calls"] = [call.as_dict() for call in self.tool_calls]
        if self.response_items:
            message["_responses_output"] = list(self.response_items)
        return message

    def as_dict(self) -> Dict[str, Any]:
        '''转换为适合日志持久化的普通字典，保留完整原始响应。'''

        result: Dict[str, Any] = {
            "content": self.content,
            "tool_calls": [call.as_dict() for call in self.tool_calls],
        }
        if self.response_items:
            result["response_items"] = list(self.response_items)
        if self.raw_response is not None:
            result["raw_response"] = self.raw_response
        return result


def _dump_raw_response(response: Any) -> Optional[Dict[str, Any]]:
    '''将 SDK 响应对象转为可 JSON 序列化的完整原始字典。'''

    if hasattr(response, "model_dump"):
        try:
            dumped = response.model_dump(mode="json")
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    if isinstance(response, dict):
        return response
    return None


def serialize_llm_error(error: BaseException) -> Dict[str, Any]:
    '''提取 LLM 请求异常的完整诊断信息，用于写入 raw response 与事件日志。'''

    payload: Dict[str, Any] = {
        "status": "error",
        "error_type": type(error).__name__,
        "message": str(error),
    }
    status_code = getattr(error, "status_code", None)
    if status_code is not None:
        payload["status_code"] = status_code
    request_id = getattr(error, "request_id", None)
    if request_id is not None:
        payload["request_id"] = request_id
    body = getattr(error, "body", None)
    if body is not None:
        try:
            json.dumps(body, ensure_ascii=False)
            payload["body"] = body
        except TypeError:
            payload["body"] = repr(body)
    http_response = getattr(error, "response", None)
    if http_response is not None:
        response_text = getattr(http_response, "text", None)
        if isinstance(response_text, str) and response_text:
            payload["response_text"] = response_text
    tb = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    if tb.strip():
        payload["traceback"] = tb
    return payload


def _normalize_tool_calls(
    tool_calls: Optional[Iterable[Any]],
) -> tuple[FunctionToolCall, ...]:
    '''把 OpenAI SDK tool call 对象转换为稳定的内部类型。'''

    normalized = []
    for call in tool_calls or []:
        arguments = call.function.arguments
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        normalized.append(
            FunctionToolCall(
                id=call.id,
                name=call.function.name,
                arguments=arguments,
            )
        )
    return tuple(normalized)


def get_image_base64_and_mime(image_path):
    """Convert image file to base64 string and get MIME type"""
    try:
        # Get MIME type based on file extension
        ext = os.path.splitext(image_path)[1].lower()
        mime_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
            ".bmp": "image/bmp",
        }
        mime_type = mime_types.get(ext, "image/jpeg")  # Default to JPEG

        # Convert image to base64
        with open(image_path, "rb") as image_file:
            base64_data = base64.b64encode(image_file.read()).decode("utf-8")
            return base64_data, mime_type
    except Exception as e:
        print(f"Error converting image to base64: {e}")
        return None, None


def send_generate_request(
    messages,
    server_url=None,
    model="meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
    api_key=None,
    max_tokens=4096,
    verbose=True,
    tools=None,
    tool_choice=None,
    parallel_tool_calls=None,
    extra_body=None,
    wire_api="chat",
    reasoning_effort=None,
    store=None,
):
    """
    Sends a request to the OpenAI-compatible API endpoint using the OpenAI client library.

    Args:
        server_url (str): The base URL of the server, e.g. "http://127.0.0.1:8000"
        messages (list): A list of message dicts, each containing role and content.
        model (str): The model to use for generation (default: "llama-4")
        max_tokens (int): Maximum number of tokens to generate (default: 4096)
        wire_api (str): "chat" or "responses" (default: "chat").
        reasoning_effort (str | None): Optional model reasoning effort.
        store (bool | None): Optional server storage flag; Responses defaults to false.

    Returns:
        LLMResponse: The generated text and native tool calls from the server.
    """
    if wire_api not in {"chat", "responses"}:
        raise ValueError("wire_api must be chat or responses")
    # Process messages to convert image paths to base64
    processed_messages = []
    for message in messages:
        processed_message = message.copy()
        if message["role"] == "user" and isinstance(message.get("content"), list):
            processed_content = []
            for c in message["content"]:
                if isinstance(c, dict) and c.get("type") == "image":
                    # Convert image path to base64 format
                    image_path = c["image"]

                    if verbose:
                        print("image_path", image_path)
                    new_image_path = image_path.replace(
                        "?", "%3F"
                    )  # Escape ? in the path

                    # Read the image file and convert to base64
                    try:
                        base64_image, mime_type = get_image_base64_and_mime(
                            new_image_path
                        )
                        if base64_image is None:
                            if verbose:
                                print(
                                    f"Warning: Could not convert image to base64: {new_image_path}"
                                )
                            continue

                        # Create the proper image_url structure with base64 data
                        processed_content.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime_type};base64,{base64_image}",
                                    "detail": "high",
                                },
                            }
                        )

                    except FileNotFoundError:
                        if verbose:
                            print(f"Warning: Image file not found: {new_image_path}")
                        continue
                    except Exception as e:
                        if verbose:
                            print(
                                f"Warning: Error processing image {new_image_path}: {e}"
                            )
                        continue
                else:
                    processed_content.append(c)

            processed_message["content"] = processed_content
        processed_messages.append(processed_message)

    # Reuse per-process OpenAI client (Keep-Alive connection pool + IPv4)
    client = _get_openai_client(api_key=api_key, server_url=server_url)

    try:
        if verbose:
            print(f"🔍 Calling model {model} via {wire_api}...")
        if wire_api == "responses":
            request_kwargs = {
                "model": model,
                "input": responses_input(processed_messages),
                "max_output_tokens": max_tokens,
                "store": False if store is None else store,
                "include": ["reasoning.encrypted_content"],
            }
            if reasoning_effort is not None:
                request_kwargs["reasoning"] = {"effort": reasoning_effort}
            if tools:
                request_kwargs["tools"] = responses_tools(tools)
            if tool_choice is not None:
                request_kwargs["tool_choice"] = responses_tool_choice(tool_choice)
            if parallel_tool_calls is not None:
                request_kwargs["parallel_tool_calls"] = parallel_tool_calls
            if extra_body:
                request_kwargs["extra_body"] = extra_body
            response = client.responses.create(**request_kwargs)
            return LLMResponse(
                content=response.output_text or None,
                tool_calls=tuple(
                    FunctionToolCall(item.call_id, item.name, item.arguments)
                    for item in response.output
                    if item.type == "function_call"
                ),
                response_items=tuple(
                    item.model_dump(mode="json", exclude_none=True)
                    for item in response.output
                ),
                raw_response=_dump_raw_response(response),
            )
        request_kwargs = {
            "model": model,
            "messages": [
                {key: value for key, value in message.items() if key != "_responses_output"}
                for message in processed_messages
            ],
            "max_completion_tokens": max_tokens,
            "n": 1,
        }
        if tools:
            request_kwargs["tools"] = tools
        if tool_choice is not None:
            request_kwargs["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            request_kwargs["parallel_tool_calls"] = parallel_tool_calls
        if extra_body:
            request_kwargs["extra_body"] = extra_body
        if reasoning_effort is not None:
            request_kwargs["reasoning_effort"] = reasoning_effort
        if store is not None:
            request_kwargs["store"] = store

        response = client.chat.completions.create(
            **request_kwargs,
        )
        # print(f"Received response: {response.choices[0].message}")

        # Extract the response content
        if response.choices and len(response.choices) > 0:
            message = response.choices[0].message
            return LLMResponse(
                content=message.content,
                tool_calls=_normalize_tool_calls(message.tool_calls),
                raw_response=_dump_raw_response(response),
            )
        else:
            if verbose:
                print(f"Unexpected response format: {response}")
            return LLMResponse(
                content=None,
                tool_calls=(),
                raw_response=_dump_raw_response(response),
            )

    except Exception as e:
        if verbose:
            print(f"Request failed: {e}")
        raise


def send_direct_request(
    llm: Any,
    messages: list[dict[str, Any]],
    sampling_params: Any,
) -> Optional[str]:
    """
    Run inference on a vLLM model instance directly without using a server.

    Args:
        llm: Initialized vLLM LLM instance (passed from external initialization)
        messages: List of message dicts with role and content (OpenAI format)
        sampling_params: vLLM SamplingParams instance (initialized externally)

    Returns:
        str: Generated response text, or None if inference fails
    """
    try:
        # Process messages to handle images (convert to base64 if needed)
        processed_messages = []
        for message in messages:
            processed_message = message.copy()
            if message["role"] == "user" and "content" in message:
                processed_content = []
                for c in message["content"]:
                    if isinstance(c, dict) and c.get("type") == "image":
                        # Convert image path to base64 format
                        image_path = c["image"]
                        new_image_path = image_path.replace("?", "%3F")

                        try:
                            base64_image, mime_type = get_image_base64_and_mime(
                                new_image_path
                            )
                            if base64_image is None:
                                print(
                                    f"Warning: Could not convert image: {new_image_path}"
                                )
                                continue

                            # vLLM expects image_url format
                            processed_content.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:{mime_type};base64,{base64_image}"
                                    },
                                }
                            )
                        except Exception as e:
                            print(
                                f"Warning: Error processing image {new_image_path}: {e}"
                            )
                            continue
                    else:
                        processed_content.append(c)

                processed_message["content"] = processed_content
            processed_messages.append(processed_message)

        print("🔍 Running direct inference with vLLM...")

        # Run inference using vLLM's chat interface
        outputs = llm.chat(
            messages=processed_messages,
            sampling_params=sampling_params,
        )

        # Extract the generated text from the first output
        if outputs and len(outputs) > 0:
            generated_text = outputs[0].outputs[0].text
            return generated_text
        else:
            print(f"Unexpected output format: {outputs}")
            return None

    except Exception as e:
        print(f"Direct inference failed: {e}")
        return None
