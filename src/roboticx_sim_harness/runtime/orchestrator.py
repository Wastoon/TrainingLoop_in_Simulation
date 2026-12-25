"""Headless Orchestrator Client with sliding-window image pruning & JSONL replay."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from roboticx_sim_harness.core.g1_specs import G1SafetyLimits
from roboticx_sim_harness.runtime.mcp_client import HarnessMCPClient
from roboticx_sim_harness.runtime.s2_client import S2ReasoningBackend


def estimate_tokens(obj: Any) -> int:
    """Deterministic lightweight token estimate (~4 chars per token)."""
    raw = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return max(1, len(raw) // 4)


class EpisodeReplayStep(BaseModel):
    step_index: int
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    status: str = "SUCCESS"
    error_code: str = "NONE"
    message: str = ""
    had_images: bool = False
    context_tokens: int = 0
    naive_unpruned_tokens: int = 0
    timestamp_s: float = Field(default_factory=time.time)


class EpisodeReplayLog(BaseModel):
    """Structured replay log compatible with DeepSeek Harness inspection & Phase 4 flywheel."""

    task_prompt: str
    model_provider: str
    model_name: str
    steps_completed: int = 0
    finished_reason: str = "max_steps"
    success: bool = False
    peak_context_tokens: int = 0
    final_context_tokens: int = 0
    naive_unpruned_tokens: int = 0
    retained_image_steps: int = 0
    pruned_image_steps: int = 0
    human_takeover_triggered: bool = False
    steps: List[EpisodeReplayStep] = Field(default_factory=list)

    def save_jsonl(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps({"meta": self.model_dump(exclude={"steps"}, mode="json")})]
        for step in self.steps:
            lines.append(json.dumps({"step": step.model_dump(mode="json")}))
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_jsonl(cls, path: Union[str, Path]) -> "EpisodeReplayLog":
        raw_lines = [
            l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()
        ]
        meta: Dict[str, Any] = {}
        steps: List[EpisodeReplayStep] = []
        for line in raw_lines:
            record = json.loads(line)
            if "meta" in record:
                meta = record["meta"]
            elif "step" in record:
                steps.append(EpisodeReplayStep(**record["step"]))
        return cls(**meta, steps=steps)


class ContextBudgetTracker:
    """Tracks pruned rolling context vs naive unpruned history token growth."""

    def __init__(self, max_image_steps: int = G1SafetyLimits.MAX_HISTORY_IMAGE_STEPS) -> None:
        self.max_image_steps = int(max_image_steps)
        self.peak_tokens: int = 0
        self.naive_tokens: int = 0

    def record_turn(self, pruned_messages: List[Dict[str, Any]], new_image_tokens: int, new_text_tokens: int) -> int:
        cur_tokens = estimate_tokens(pruned_messages)
        self.peak_tokens = max(self.peak_tokens, cur_tokens)
        self.naive_tokens += new_image_tokens + new_text_tokens
        return cur_tokens


class HeadlessOrchestrator:
    """Layer 4 batch/headless client connecting any S2 backend to the G1 MCP Server."""

    def __init__(
        self,
        mcp_client: HarnessMCPClient,
        s2_backend: S2ReasoningBackend,
        max_history_image_steps: int = G1SafetyLimits.MAX_HISTORY_IMAGE_STEPS,
    ) -> None:
        self.mcp_client = mcp_client
        self.s2_backend = s2_backend
        self.max_history_image_steps = int(max_history_image_steps)

    def _build_rolling_messages(
        self,
        system_prompt: str,
        task_prompt: str,
        turn_records: List[Dict[str, Any]],
        initial_images: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        user_msg: Dict[str, Any] = {"role": "user", "content": task_prompt}
        if initial_images and len(turn_records) == 0:
            user_msg["images"] = dict(initial_images)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            user_msg,
        ]
        total = len(turn_records)
        keep_cutoff = max(0, total - self.max_history_image_steps)

        for idx, rec in enumerate(turn_records):
            messages.append(
                {
                    "role": "assistant",
                    "content": rec["assistant_content"],
                    "tool_calls": rec["assistant_tool_calls"],
                }
            )
            keep_img = idx >= keep_cutoff
            compact_result = dict(rec["tool_result"])
            raw_images = compact_result.pop("images", {}) or {}
            compact_result["images_pruned"] = bool(raw_images) and not keep_img
            tool_msg: Dict[str, Any] = {
                "role": "tool",
                "name": rec["tool_name"],
                "tool_call_id": rec["call_id"],
                "content": json.dumps(compact_result, ensure_ascii=False),
            }
            if keep_img and raw_images:
                tool_msg["images"] = raw_images
            messages.append(tool_msg)
        return messages

    def run_episode(
        self,
        task_prompt: str,
        max_steps: int = 20,
        max_context_tokens: int = 45000,
        on_step: Optional[Callable[[EpisodeReplayStep], None]] = None,
        human_takeover_predicate: Optional[Callable[[EpisodeReplayStep], bool]] = None,
        initial_images: Optional[Dict[str, str]] = None,
    ) -> EpisodeReplayLog:
        tools = self.mcp_client.list_tools()
        specs = self.mcp_client.read_resource("g1://embodiment/specs")
        skills = self.mcp_client.read_resource("g1://skills/active")

        system_prompt = (
            f"You control Unitree G1 ({specs.get('embodiment', 'g1_29dof')}) via MCP tools. "
            f"Safety limits: {json.dumps(specs.get('safety_limits', {}))}. "
            f"Active skills count: symbolic={skills.get('symbolic_skills', {}).get('count', 0)}, "
            f"s1={len(skills.get('learned_s1_skills', []))}. "
            "Call one MCP tool per step to inspect, plan, and execute safely; when done, reply concisely without tool calls."
        )

        tracker = ContextBudgetTracker(max_image_steps=self.max_history_image_steps)
        turn_records: List[Dict[str, Any]] = []
        replay_steps: List[EpisodeReplayStep] = []
        base_tokens = estimate_tokens([system_prompt, task_prompt])
        tracker.naive_tokens = base_tokens
        finished_reason = "max_steps"
        human_takeover = False
        success = False

        for step_num in range(1, max_steps + 1):
            messages = self._build_rolling_messages(
                system_prompt,
                task_prompt,
                turn_records,
                initial_images=initial_images,
            )
            ctx_tokens = estimate_tokens(messages)
            if ctx_tokens > max_context_tokens:
                finished_reason = "context_overflow"
                break
            tracker.peak_tokens = max(tracker.peak_tokens, ctx_tokens)

            s2_resp = self.s2_backend.generate(messages, tools)
            if not s2_resp.tool_calls:
                finished_reason = s2_resp.finish_reason or "stop"
                success = True
                break

            call = s2_resp.tool_calls[0]
            try:
                result = self.mcp_client.call_tool(call.name, call.arguments)
            except Exception as exc:
                result = {
                    "status": "FAILED",
                    "error_code": "INVALID_TOOL_CALL",
                    "message": (
                        f"Tool call failed ({type(exc).__name__}): {exc}. "
                        "Verify tool name and schema arguments."
                    ),
                }
            had_images = bool(result.get("images"))
            img_toks = estimate_tokens(result.get("images", {})) if had_images else 0
            txt_only = {k: v for k, v in result.items() if k != "images"}
            txt_toks = estimate_tokens(txt_only)

            turn_records.append(
                {
                    "assistant_content": s2_resp.content,
                    "assistant_tool_calls": [
                        {
                            "id": call.call_id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                        }
                    ],
                    "call_id": call.call_id,
                    "tool_name": call.name,
                    "tool_result": result,
                    "had_images": had_images,
                }
            )
            messages_after = self._build_rolling_messages(system_prompt, task_prompt, turn_records)
            cur_tokens = tracker.record_turn(messages_after, img_toks, txt_toks)

            step_rec = EpisodeReplayStep(
                step_index=step_num,
                tool_name=call.name,
                arguments=call.arguments,
                status=str(result.get("status", "SUCCESS")),
                error_code=str(result.get("error_code", "NONE")),
                message=str(result.get("message", "")),
                had_images=had_images,
                context_tokens=cur_tokens,
                naive_unpruned_tokens=tracker.naive_tokens,
            )
            replay_steps.append(step_rec)
            if on_step is not None:
                on_step(step_rec)
            if human_takeover_predicate is not None and human_takeover_predicate(step_rec):
                human_takeover = True
                finished_reason = "human_takeover"
                break

        if not human_takeover and len(replay_steps) == max_steps and finished_reason == "max_steps":
            success = True

        total_turns = len(turn_records)
        keep_cutoff = max(0, total_turns - self.max_history_image_steps)
        retained_img = sum(1 for i, r in enumerate(turn_records) if i >= keep_cutoff and r["had_images"])
        pruned_img = sum(1 for i, r in enumerate(turn_records) if i < keep_cutoff and r["had_images"])
        final_msgs = self._build_rolling_messages(system_prompt, task_prompt, turn_records)
        final_tokens = estimate_tokens(final_msgs)
        tracker.peak_tokens = max(tracker.peak_tokens, final_tokens)

        return EpisodeReplayLog(
            task_prompt=task_prompt,
            model_provider=self.s2_backend.provider,
            model_name=self.s2_backend.model,
            steps_completed=len(replay_steps),
            finished_reason=finished_reason,
            success=success,
            peak_context_tokens=tracker.peak_tokens,
            final_context_tokens=final_tokens,
            naive_unpruned_tokens=tracker.naive_tokens,
            retained_image_steps=retained_img,
            pruned_image_steps=pruned_img,
            human_takeover_triggered=human_takeover,
            steps=replay_steps,
        )
