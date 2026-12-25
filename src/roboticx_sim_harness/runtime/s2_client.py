"""Multi-backend S2 reasoning clients (DeepSeek / OpenAI / local vLLM / Scripted)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Union
import urllib.error
import urllib.request

from roboticx_sim_harness.config import S2ModelConfig, get_repo_root, load_yaml_file


@dataclass(frozen=True)
class S2ToolCall:
    call_id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class S2Response:
    content: str = ""
    tool_calls: List[S2ToolCall] = field(default_factory=list)
    model: str = ""
    provider: str = ""
    estimated_prompt_tokens: int = 0
    finish_reason: str = "stop"


class S2ReasoningBackend(Protocol):
    """Unified S2 model backend protocol consumed by HeadlessOrchestrator."""

    provider: str
    model: str

    def generate(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Sequence[Dict[str, Any]],
    ) -> S2Response:
        ...


def _format_openai_tools(mcp_tools: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
            },
        }
        for t in mcp_tools
    ]


def _parse_fallback_tool_calls(content: str) -> List[S2ToolCall]:
    """Parse <tool_call>{...}</tool_call> or fenced JSON tool-call blocks from text content."""
    if not content:
        return []
    calls: List[S2ToolCall] = []

    def _append_obj(obj: Any) -> None:
        if isinstance(obj, list):
            for item in obj:
                _append_obj(item)
            return
        if not isinstance(obj, dict):
            return
        name = obj.get("name")
        if not isinstance(name, str) or not name.strip():
            return
        args = obj.get("arguments", obj.get("args", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        calls.append(
            S2ToolCall(
                call_id=str(obj.get("id", f"fallback_{len(calls) + 1}")),
                name=name.strip(),
                arguments=args,
            )
        )

    tag_matches = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", content, flags=re.DOTALL)
    for raw in tag_matches:
        try:
            _append_obj(json.loads(raw))
        except json.JSONDecodeError:
            continue
    if calls:
        return calls

    # Support models (e.g., Qwen2-VL-7B-Instruct) that omit closing </tool_call>
    decoder = json.JSONDecoder()
    for match in re.finditer(r"<tool_call>", content):
        brace_idx = content.find("{", match.end())
        if brace_idx == -1:
            continue
        try:
            parsed, _end_idx = decoder.raw_decode(content, brace_idx)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "name" in parsed:
            _append_obj(parsed)
    if calls:
        return calls

    fence_matches = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", content, flags=re.DOTALL)
    for raw in fence_matches:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "name" in parsed:
            _append_obj(parsed)
    return calls


def _build_image_blocks(base_text: str, images: Dict[str, Any]) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    if base_text:
        blocks.append({"type": "text", "text": base_text})
    for _cam_name, img_val in images.items():
        url = (
            img_val
            if str(img_val).startswith(("http://", "https://", "data:"))
            else f"data:image/png;base64,{img_val}"
        )
        blocks.append({"type": "image_url", "image_url": {"url": url, "detail": "low"}})
    return blocks


def _adapt_message_for_vision(msg: Dict[str, Any], supports_vision: bool) -> Dict[str, Any]:
    """Strip inline image blobs for text-only S2 models (e.g., deepseek-chat)."""
    images = msg.get("images")
    if not images:
        return {k: v for k, v in msg.items() if k != "images"}

    cleaned = {k: v for k, v in msg.items() if k != "images"}
    base_text = str(cleaned.get("content", ""))
    if supports_vision:
        cleaned["content"] = _build_image_blocks(base_text, images)
    else:
        cams = ", ".join(sorted(images.keys()))
        suffix = f"\n[image omitted for text-only model: cameras={cams}]"
        cleaned["content"] = f"{base_text}{suffix}"
    return cleaned


def _adapt_messages_split_tool_images(
    messages: Sequence[Dict[str, Any]],
    supports_vision: bool,
) -> List[Dict[str, Any]]:
    """Keep role='tool' content strictly as text and attach images in a follow-up user message."""
    out: List[Dict[str, Any]] = []
    for msg in messages:
        images = msg.get("images")
        if msg.get("role") == "tool" and images and supports_vision:
            cleaned = {k: v for k, v in msg.items() if k != "images"}
            cleaned["content"] = str(cleaned.get("content", ""))
            out.append(cleaned)
            cam_names = ", ".join(sorted(images.keys()))
            out.append(
                {
                    "role": "user",
                    "content": _build_image_blocks(
                        f"Latest camera observations ({cam_names}) from tool '{cleaned.get('name', 'tool')}'.",
                        images,
                    ),
                }
            )
        else:
            out.append(_adapt_message_for_vision(msg, supports_vision=supports_vision))
    return out


def _format_tool_catalog_prompt(mcp_tools: Sequence[Dict[str, Any]]) -> str:
    """Format a compact text tool catalog for models lacking native OpenAI tool templates."""
    lines = [
        "Available MCP tools (call exactly ONE tool per turn):",
    ]
    for t in mcp_tools:
        schema = t.get("inputSchema", {}) or {}
        props = list((schema.get("properties") or {}).keys())
        req = set(schema.get("required") or [])
        params = ", ".join(f"{p}*" if p in req else p for p in props)
        desc = str(t.get("description", "")).strip()
        lines.append(f"- {t['name']}({params}): {desc}")
    lines.append(
        'To call a tool, respond ONLY with <tool_call>{"name": "<tool_name>", "arguments": {...}}</tool_call> '
        "(no extra text). Required parameters are marked with *. "
        "When the task is complete, reply with plain text without <tool_call>."
    )
    return "\n".join(lines)


def _adapt_messages_for_prompt_tools(
    messages: Sequence[Dict[str, Any]],
    tools: Sequence[Dict[str, Any]],
    supports_vision: bool,
) -> List[Dict[str, Any]]:
    """Inject tool catalog into system prompt and rewrite tool turns for plain chat templates."""
    out: List[Dict[str, Any]] = []
    catalog = _format_tool_catalog_prompt(tools) if tools else ""
    injected = False

    for msg in messages:
        role = msg.get("role")
        if role == "system" and catalog and not injected:
            sys_copy = dict(msg)
            sys_copy["content"] = f"{msg.get('content', '')}\n\n{catalog}".strip()
            out.append(sys_copy)
            injected = True
            continue
        if role == "assistant" and msg.get("tool_calls"):
            raw_calls = msg.get("tool_calls") or []
            call_tags: List[str] = []
            for tc in raw_calls:
                fn = tc.get("function", {}) or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = (
                        json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                    )
                except (json.JSONDecodeError, TypeError, ValueError):
                    parsed_args = {}
                call_tags.append(
                    "<tool_call>"
                    + json.dumps({"name": fn.get("name", ""), "arguments": parsed_args})
                    + "</tool_call>"
                )
            text = "\n".join(call_tags)
            out.append({"role": "assistant", "content": text})
            continue
        if role == "tool":
            name = msg.get("name", "tool")
            raw_content = str(msg.get("content", ""))
            if len(raw_content) > 1200:
                raw_content = raw_content[:1200] + "...[truncated]"
            base_text = f"Tool '{name}' returned: {raw_content}"
            rewritten = {
                "role": "user",
                "content": base_text,
            }
            if msg.get("images"):
                rewritten["images"] = msg["images"]
            out.append(_adapt_message_for_vision(rewritten, supports_vision=supports_vision))
            continue
        out.append(_adapt_message_for_vision(msg, supports_vision=supports_vision))

    if catalog and not injected:
        out.insert(0, {"role": "system", "content": catalog})
    return out


class OpenAICompatibleS2Client:
    """OpenAI-compatible S2 client covering DeepSeek API, OpenAI API, and local vLLM/SGLang."""

    def __init__(self, config: S2ModelConfig, api_key: Optional[str] = None) -> None:
        self.config = config
        self.provider = config.provider
        env_base = os.environ.get(config.base_url_env, "") if config.base_url_env else ""
        env_model = os.environ.get(config.model_env, "") if config.model_env else ""
        self.base_url = env_base.strip() or config.base_url
        self.model = env_model.strip() or config.model
        self._api_key = api_key if api_key is not None else os.environ.get(config.api_key_env, "")
        self.supports_vision = config.supports_vision
        if config.provider == "local_vllm":
            vis_env = os.environ.get("LOCAL_VLLM_SUPPORTS_VISION", "").strip().lower()
            if vis_env in ("0", "false", "no", "off"):
                self.supports_vision = False
            elif vis_env in ("1", "true", "yes", "on"):
                self.supports_vision = True
        self._prefer_split_tool_images = False
        self._prompt_tools = (
            config.provider == "local_vllm"
            and os.environ.get("LOCAL_VLLM_PROMPT_TOOLS", "").strip().lower()
            in ("1", "true", "yes", "on")
        )

    def build_request_payload(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Sequence[Dict[str, Any]],
        split_tool_images: bool = False,
    ) -> Dict[str, Any]:
        if self._prompt_tools:
            adapted = _adapt_messages_for_prompt_tools(
                messages, tools, supports_vision=self.supports_vision
            )
            return {
                "model": self.model,
                "messages": adapted,
                "temperature": self.config.temperature,
                "max_tokens": min(self.config.max_tokens, 256),
            }
        if split_tool_images:
            adapted = _adapt_messages_split_tool_images(
                messages, supports_vision=self.supports_vision
            )
        else:
            adapted = [
                _adapt_message_for_vision(m, supports_vision=self.supports_vision)
                for m in messages
            ]
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": adapted,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if tools:
            payload["tools"] = _format_openai_tools(tools)
            payload["tool_choice"] = "auto"
        return payload

    def _post_chat_completions(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = self.base_url.rstrip("/") + "/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key or 'EMPTY'}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Sequence[Dict[str, Any]],
    ) -> S2Response:
        if not self._api_key and self.config.provider != "local_vllm":
            raise RuntimeError(
                f"Missing API key in env var {self.config.api_key_env!r} "
                f"for S2 provider {self.config.provider!r}."
            )
        payload = self.build_request_payload(
            messages, tools, split_tool_images=self._prefer_split_tool_images
        )
        try:
            body = self._post_chat_completions(payload)
        except urllib.error.HTTPError as exc:
            err_detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            has_tool_list_content = any(
                m.get("role") == "tool" and isinstance(m.get("content"), list)
                for m in payload.get("messages", [])
            )
            if exc.code == 400 and not self._prefer_split_tool_images and has_tool_list_content:
                self._prefer_split_tool_images = True
                retry_payload = self.build_request_payload(
                    messages, tools, split_tool_images=True
                )
                try:
                    body = self._post_chat_completions(retry_payload)
                except urllib.error.HTTPError as retry_exc:
                    retry_detail = (
                        retry_exc.read().decode("utf-8", errors="replace")
                        if retry_exc.fp
                        else str(retry_exc)
                    )
                    if retry_exc.code == 400 and self.supports_vision:
                        self.supports_vision = False
                        text_payload = self.build_request_payload(
                            messages, tools, split_tool_images=False
                        )
                        body = self._post_chat_completions(text_payload)
                    else:
                        raise RuntimeError(
                            f"S2 HTTP {retry_exc.code} from {self.base_url} ({self.model}): {retry_detail}"
                        ) from retry_exc
            elif exc.code == 400 and self.supports_vision and any(
                k in err_detail.lower() for k in ("image", "multimodal", "vision")
            ):
                self.supports_vision = False
                text_payload = self.build_request_payload(
                    messages, tools, split_tool_images=False
                )
                body = self._post_chat_completions(text_payload)
            else:
                raise RuntimeError(
                    f"S2 HTTP {exc.code} from {self.base_url} ({self.model}): {err_detail}"
                ) from exc

        choice = body["choices"][0]
        msg = choice["message"]
        calls: List[S2ToolCall] = []
        for raw_call in msg.get("tool_calls") or []:
            fn = raw_call["function"]
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}
            else:
                args = dict(raw_args or {})
            calls.append(
                S2ToolCall(
                    call_id=raw_call.get("id", f"call_{len(calls)}"),
                    name=fn["name"],
                    arguments=args if isinstance(args, dict) else {},
                )
            )
        content_text = str(msg.get("content") or "")
        if not calls and content_text:
            calls = _parse_fallback_tool_calls(content_text)
        return S2Response(
            content=content_text,
            tool_calls=calls,
            model=self.model,
            provider=self.provider,
            estimated_prompt_tokens=int(body.get("usage", {}).get("prompt_tokens", 0)),
            finish_reason=str(choice.get("finish_reason", "stop")),
        )


ScriptedPolicyFn = Callable[
    [int, Sequence[Dict[str, Any]], Sequence[Dict[str, Any]]], S2Response
]


class ScriptedS2Backend:
    """Deterministic local S2 backend for CI, 20-step benchmarks, and flywheel simulation."""

    def __init__(
        self,
        policy_fn: ScriptedPolicyFn,
        provider: str = "scripted",
        model: str = "deterministic-s2-v1",
    ) -> None:
        self._policy_fn = policy_fn
        self.provider = provider
        self.model = model
        self._turn = 0

    def reset(self) -> None:
        self._turn = 0

    def generate(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Sequence[Dict[str, Any]],
    ) -> S2Response:
        resp = self._policy_fn(self._turn, messages, tools)
        self._turn += 1
        if not resp.model:
            resp.model = self.model
        if not resp.provider:
            resp.provider = self.provider
        return resp


def create_s2_backend(
    provider: str = "deepseek",
    config_root: Optional[Union[str, Path]] = None,
    scripted_policy: Optional[ScriptedPolicyFn] = None,
) -> S2ReasoningBackend:
    """Factory loading an OpenAI-compatible S2 backend from ``configs/s2_models/``."""
    if provider == "scripted":
        if scripted_policy is None:
            raise ValueError("scripted_policy is required when provider='scripted'.")
        return ScriptedS2Backend(scripted_policy)
    root = Path(config_root) if config_root is not None else get_repo_root() / "configs"
    cfg = S2ModelConfig(**load_yaml_file(root / "s2_models" / f"{provider}.yaml"))
    return OpenAICompatibleS2Client(cfg)
