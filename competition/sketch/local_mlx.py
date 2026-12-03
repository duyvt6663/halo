"""Run Qwen3-VL locally with MLX as a sketch-task policy (Apple silicon only; preview baselines, not the GPU eval)."""

import base64
import io
import json
import re

from PIL import Image

_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def _to_hf(messages: list[dict]) -> tuple[list[dict], list[Image.Image]]:
    """OpenAI-style messages to the processor's format, collecting images in order."""
    images, out = [], []
    for message in messages:
        if isinstance(message.get("content"), list):
            parts = []
            for part in message["content"]:
                if part["type"] == "image_url":
                    data = part["image_url"]["url"].split(",", 1)[1]
                    images.append(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"))
                    parts.append({"type": "image"})
                else:
                    parts.append({"type": "text", "text": part["text"]})
            out.append({"role": message["role"], "content": parts})
        elif message["role"] == "assistant" and message.get("tool_calls"):
            calls = [
                {
                    "type": "function",
                    "function": {
                        "name": c["function"]["name"],
                        "arguments": json.loads(c["function"]["arguments"] or "{}"),
                    },
                }
                for c in message["tool_calls"]
            ]
            out.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
        else:
            out.append({"role": message["role"], "content": message.get("content") or ""})
    return out, images


class MLXPolicy:
    def __init__(self, model: str = "mlx-community/Qwen3-VL-4B-Instruct-8bit", max_tokens: int = 512):
        from mlx_vlm import load  # noqa: PLC0415 - Apple silicon only, absent from the Halo image

        self.model, self.processor = load(model)
        self.max_tokens = max_tokens
        self.calls = 0

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        from mlx_vlm import generate  # noqa: PLC0415 - Apple silicon only, absent from the Halo image

        hf_messages, images = _to_hf(messages)
        prompt = self.processor.apply_chat_template(
            hf_messages, tools=tools, add_generation_prompt=True, tokenize=False
        )
        result = generate(
            self.model,
            self.processor,
            prompt,
            image=images,
            max_tokens=self.max_tokens,
            temperature=0.0,
            verbose=False,
        )
        text = result.text if hasattr(result, "text") else str(result)
        calls = []
        for number, match in enumerate(_TOOL_CALL.finditer(text)):
            try:
                payload = json.loads(match.group(1))
                calls.append(
                    {
                        "id": f"call_{len(messages)}_{number}",
                        "type": "function",
                        "function": {
                            "name": payload.get("name", ""),
                            "arguments": json.dumps(payload.get("arguments", {})),
                        },
                    }
                )
            except json.JSONDecodeError:
                calls.append(
                    {
                        "id": f"call_{len(messages)}_{number}",
                        "type": "function",
                        "function": {"name": "invalid", "arguments": "{}"},
                    }
                )
        content = _TOOL_CALL.sub("", text).strip() or None
        message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = calls
        return message
