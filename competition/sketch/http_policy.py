"""A sketch-task policy that calls an OpenAI-compatible chat endpoint, such as vLLM, with the standard library."""

import json
from urllib.request import Request, urlopen


class HTTPPolicy:
    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float,
        top_p: float,
        seed: int,
        max_tokens: int = 512,
        api_key: str | None = None,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.temperature, self.top_p, self.seed, self.max_tokens = (
            model,
            temperature,
            top_p,
            seed,
            max_tokens,
        )
        self.completion_tokens = 0
        self.prompt_tokens = 0
        # A named client: some proxies (Cloudflare error 1010) refuse Python-urllib's default User-Agent.
        self.headers = {"Content-Type": "application/json", "User-Agent": "halo-sketch-eval/1.0"} | (
            {"Authorization": f"Bearer {api_key}"} if api_key else {}
        )

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
        }
        request = Request(self.url, data=json.dumps(body).encode(), headers=self.headers)
        with urlopen(request, timeout=300) as response:  # noqa: S310 - an OpenAI-compatible endpoint the caller names
            payload = json.loads(response.read())
        message = payload["choices"][0]["message"]
        out = {"role": "assistant", "content": message.get("content")}
        calls = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["function"]["name"], "arguments": call["function"]["arguments"]},
            }
            for call in message.get("tool_calls") or []
        ]
        if calls:
            out["tool_calls"] = calls
        usage = payload.get("usage") or {}
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        return out
