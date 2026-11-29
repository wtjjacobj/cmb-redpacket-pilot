"""Unified stateless local VLM client supporting in-process MLX-VLM (+ LoRA adapter)
and local OpenAI-compatible servers (mlx_vlm.server / llama-server)."""

from __future__ import annotations

import base64
import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .schemas import SYSTEM_PROMPT_CORE, PerceptionFrame, StepDecision, build_step_user_prompt, parse_step_decision


@dataclass
class InferenceResult:
    raw_text: str
    decision: Optional[StepDecision]
    parse_error: Optional[str]
    elapsed_sec: float
    prompt_tokens: int = 0
    generation_tokens: int = 0
    model_id: str = ""
    adapter_path: Optional[str] = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.generation_tokens


class LocalMLXClient:
    """In-process Apple Silicon MLX-VLM engine (supports optional distilled LoRA adapter).

    Enforces single-model memory hygiene: call .unload() before loading a different heavy model.
    """

    def __init__(
        self,
        model_path: str,
        adapter_path: Optional[str] = None,
        max_tokens: int = 384,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ):
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.enable_thinking = enable_thinking
        self._model: Any = None
        self._processor: Any = None
        self._config: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        kwargs: dict[str, Any] = {}
        if self.adapter_path and Path(self.adapter_path).exists():
            kwargs["adapter_path"] = str(self.adapter_path)
        self._model, self._processor = load(self.model_path, **kwargs)
        self._config = load_config(self.model_path)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._config = None
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass

    def _build_chat_prompt(self, system_prompt: str, user_prompt: str, enable_thinking: Optional[bool] = None) -> str:
        from mlx_vlm.prompt_utils import apply_chat_template

        think_flag = self.enable_thinking if enable_thinking is None else enable_thinking
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            return apply_chat_template(
                self._processor,
                self._config,
                messages,
                num_images=1,
                enable_thinking=think_flag,
            )
        except TypeError:
            return apply_chat_template(
                self._processor,
                self._config,
                messages,
                num_images=1,
            )

    def decide(
        self,
        frame: PerceptionFrame,
        domain: str,
        goal: str,
        subtask: Optional[str] = None,
        recent_steps: Optional[list[str]] = None,
        extra_context: Optional[str] = None,
        use_som_image: bool = True,
        force_thinking: Optional[bool] = None,
    ) -> InferenceResult:
        self.load()
        from mlx_vlm import generate

        user_prompt = build_step_user_prompt(
            frame=frame,
            domain=domain,
            goal=goal,
            subtask=subtask,
            recent_steps=recent_steps,
            extra_context=extra_context,
        )
        # Auto-enable CoT thinking ONLY on real quiz pages (never on feed previews)
        ocr_t = frame.full_ocr_text or ""
        is_quiz_screen = (
            domain == "xueqiu"
            and (
                ("A." in ocr_t and "B." in ocr_t)
                or ("ETF划划看" in ocr_t and "/6" in ocr_t)
            )
        )
        think_flag = force_thinking if force_thinking is not None else (self.enable_thinking or is_quiz_screen)
        step_max_tokens = max(self.max_tokens, 1536) if think_flag else self.max_tokens

        formatted = self._build_chat_prompt(SYSTEM_PROMPT_CORE, user_prompt, enable_thinking=think_flag)
        img_path = frame.som_image_path if (use_som_image and frame.som_image_path) else frame.image_path

        t0 = time.perf_counter()
        result = generate(
            self._model,
            self._processor,
            formatted,
            [img_path],
            max_tokens=step_max_tokens,
            temperature=self.temperature,
            verbose=False,
        )
        elapsed = time.perf_counter() - t0

        raw_text = result.text if hasattr(result, "text") else str(result)
        p_toks = int(getattr(result, "prompt_tokens", 0) or 0)
        g_toks = int(getattr(result, "generation_tokens", 0) or 0)
        decision, err = parse_step_decision(raw_text, default_domain=domain)
        return InferenceResult(
            raw_text=raw_text,
            decision=decision,
            parse_error=err,
            elapsed_sec=round(elapsed, 3),
            prompt_tokens=p_toks,
            generation_tokens=g_toks,
            model_id=self.model_path,
            adapter_path=self.adapter_path,
        )


class LocalOpenAIClient:
    """Client for persistent local OpenAI-compatible endpoints (mlx_vlm.server / llama-server)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8810/v1",
        model: str = "mlx-community/Qwen3.5-9B-MLX-4bit",
        max_tokens: int = 384,
        temperature: float = 0.0,
        timeout: float = 90.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout

    def decide(
        self,
        frame: PerceptionFrame,
        domain: str,
        goal: str,
        subtask: Optional[str] = None,
        recent_steps: Optional[list[str]] = None,
        extra_context: Optional[str] = None,
        use_som_image: bool = True,
        force_thinking: Optional[bool] = None,
    ) -> InferenceResult:
        import os
        from openai import OpenAI

        img_path = Path(frame.som_image_path if (use_som_image and frame.som_image_path) else frame.image_path)
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        mime = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        user_prompt = build_step_user_prompt(
            frame=frame,
            domain=domain,
            goal=goal,
            subtask=subtask,
            recent_steps=recent_steps,
            extra_context=extra_context,
        )

        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("PILOT_OPENAI_API_KEY") or "local-none"
        client = OpenAI(base_url=self.base_url, api_key=api_key, timeout=self.timeout)
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_CORE},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
        )
        elapsed = time.perf_counter() - t0
        raw_text = (resp.choices[0].message.content or "") if resp.choices else ""
        usage = getattr(resp, "usage", None)
        p_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
        g_toks = int(getattr(usage, "completion_tokens", 0) or 0)
        decision, err = parse_step_decision(raw_text, default_domain=domain)
        return InferenceResult(
            raw_text=raw_text,
            decision=decision,
            parse_error=err,
            elapsed_sec=round(elapsed, 3),
            prompt_tokens=p_toks,
            generation_tokens=g_toks,
            model_id=self.model,
        )


class MiniMaxCodingPlanVLMClient:
    """Multimodal VLM client for MiniMax Coding/Token Plan (/v1/coding_plan/vlm)."""

    def __init__(
        self,
        endpoint: str = "https://api.minimaxi.com/v1/coding_plan/vlm",
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ):
        self.endpoint = endpoint.strip()
        self.api_key = (api_key or "").strip()
        self.timeout = timeout

    def decide(
        self,
        frame: PerceptionFrame,
        domain: str,
        goal: str,
        subtask: Optional[str] = None,
        recent_steps: Optional[list[str]] = None,
        extra_context: Optional[str] = None,
        use_som_image: bool = True,
        force_thinking: Optional[bool] = None,
    ) -> InferenceResult:
        import json
        import os
        import urllib.request

        img_path = Path(frame.som_image_path if (use_som_image and frame.som_image_path) else frame.image_path)
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        mime = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        user_prompt = build_step_user_prompt(
            frame=frame,
            domain=domain,
            goal=goal,
            subtask=subtask,
            recent_steps=recent_steps,
            extra_context=extra_context,
        )
        full_prompt = (
            f"{SYSTEM_PROMPT_CORE}\n\n{user_prompt}\n\n"
            "请只输出一行严格合法的 JSON 对象，不要输出 markdown 代码块或任何多余说明。"
        )
        key = (
            self.api_key
            or os.environ.get("MINIMAX_API_KEY")
            or os.environ.get("PILOT_OPENAI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        payload = json.dumps(
            {
                "prompt": full_prompt,
                "image_url": f"data:{mime};base64,{b64}",
            },
            ensure_ascii=False,
        ).encode("utf-8")

        t0 = time.perf_counter()
        raw_text = ""
        err: Optional[str] = None
        try:
            req = urllib.request.Request(
                self.endpoint,
                data=payload,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            base_resp = body.get("base_resp") or {}
            if base_resp.get("status_code", 0) != 0:
                err = f"minimax_vlm_err:{base_resp.get('status_code')}:{base_resp.get('status_msg')}"
            else:
                raw_text = str(body.get("content") or "")
        except Exception as exc:
            err = f"minimax_vlm_http_err:{type(exc).__name__}:{exc}"

        elapsed = time.perf_counter() - t0
        if err is not None:
            return InferenceResult(
                raw_text=raw_text,
                decision=None,
                parse_error=err,
                elapsed_sec=round(elapsed, 3),
                prompt_tokens=0,
                generation_tokens=0,
                model_id="minimax-coding-plan-vlm",
            )
        decision, parse_err = parse_step_decision(raw_text, default_domain=domain)
        return InferenceResult(
            raw_text=raw_text,
            decision=decision,
            parse_error=parse_err,
            elapsed_sec=round(elapsed, 3),
            prompt_tokens=0,
            generation_tokens=0,
            model_id="minimax-coding-plan-vlm",
        )
