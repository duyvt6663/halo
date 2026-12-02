"""OpenAI-compatible chat client for the poster pilot."""

import ipaddress
import json
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

_REQUEST_TIMEOUT_SECONDS = 60
_MAX_COMPLETION_TOKENS = 384


class _NoRedirect(HTTPRedirectHandler):
    """Treat a redirect as an endpoint error before forwarding any credentials."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _is_loopback(hostname: str) -> bool:
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _assistant_message(payload: object) -> dict:
    """Read the first choice and retain fields accepted in a subsequent chat request."""
    try:
        message = payload["choices"][0]["message"]
        role = message["role"]
        content = message.get("content")
        calls = message.get("tool_calls")
    except (AttributeError, IndexError, KeyError, TypeError):
        raise RuntimeError("Chat endpoint response has no first assistant message.") from None

    if role != "assistant" or (content is not None and not isinstance(content, str)):
        raise RuntimeError("Chat endpoint returned an invalid assistant message.")
    result = {"role": "assistant", "content": content}
    if calls is None:
        return result
    if not isinstance(calls, list):
        raise RuntimeError("Chat endpoint returned an invalid tool call list.")

    result["tool_calls"] = []
    for call in calls:
        try:
            call_id = call["id"]
            kind = call["type"]
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
        except (KeyError, TypeError):
            raise RuntimeError("Chat endpoint returned a malformed tool call.") from None
        if (
            kind != "function"
            or not isinstance(call_id, str)
            or not call_id
            or not isinstance(name, str)
            or not name
            or not isinstance(arguments, str)
        ):
            raise RuntimeError("Chat endpoint returned a malformed tool call.")
        result["tool_calls"].append(
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        )
    return result


class ChatModel:
    """Call an existing chat endpoint with fixed generation settings."""

    def __init__(self, base_url: str, model: str, api_key: str | None, seed: int):
        try:
            parts = urlsplit(base_url)
            hostname = parts.hostname
            port = parts.port
        except ValueError:
            raise ValueError("Chat endpoint URL is invalid.") from None
        if (
            not hostname
            or port == 0
            or not parts.path.rstrip("/").endswith("/v1")
            or parts.username is not None
            or parts.query
            or parts.fragment
        ):
            raise ValueError("Chat endpoint URL must end in /v1 and contain no credentials, query, or fragment.")
        if parts.scheme != "https" and (parts.scheme != "http" or not _is_loopback(hostname)):
            raise ValueError("Chat endpoint requires HTTPS except on loopback.")

        self._url = parts._replace(path=parts.path.rstrip("/") + "/chat/completions").geturl()
        self._model = model
        self._seed = seed
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": 0,
            "seed": self._seed,
            "max_tokens": _MAX_COMPLETION_TOKENS,
        }
        if tools:
            payload.update(tools=tools, parallel_tool_calls=False)

        request = Request(self._url, data=json.dumps(payload).encode(), headers=self._headers, method="POST")
        try:
            with self._opener.open(request, timeout=_REQUEST_TIMEOUT_SECONDS) as response:
                response_body = response.read()
        except HTTPError as error:
            error.close()
            raise RuntimeError(f"Chat endpoint returned HTTP {error.code}.") from None
        except TimeoutError:
            raise RuntimeError("Chat endpoint request timed out.") from None
        except (HTTPException, OSError, ValueError) as error:
            if isinstance(error, URLError) and isinstance(error.reason, TimeoutError):
                raise RuntimeError("Chat endpoint request timed out.") from None
            raise RuntimeError("Chat endpoint request failed. Check the endpoint and server availability.") from None

        try:
            response_payload = json.loads(response_body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise RuntimeError("Chat endpoint returned invalid JSON.") from None
        return _assistant_message(response_payload)
