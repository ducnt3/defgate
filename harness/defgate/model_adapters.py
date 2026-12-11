"""Model backends behind one interface: complete(system_prompt, transcript_text) -> (reply_text, usage dict).

- api:<model>   Claude through the Messages API (the confirm runs used api:claude-sonnet-5-5).
- gpt-oss-120b, qwen3.8-27b
                open-weight models behind vLLM's OpenAI-compatible API (the confirm runs used vLLM v0.34.0 with
                openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a and
                Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0, served under these names).
- cli:<model>   headless Claude Code with no built-in tools, no MCP servers and no settings sources, run from an empty
                directory (development and pilot runs only).

Credentials come from the environment, never from files in this repository:
- ANTHROPIC_API_KEY, or ANTHROPIC_API_KEY_FILE: a file with one key per line, used in order (see AnthropicApiBackend);
- VLLM_BASE_URL (for example http://localhost:8000) and VLLM_API_KEY for the open-weight models.
"""
import json
import os
import pathlib
import subprocess
import tempfile
import threading
import time

ISOLATED_CWD = pathlib.Path(tempfile.gettempdir()) / "sla-isolated-cwd"  # name kept: the CLI may show its cwd to the model
OPEN_WEIGHT = ("gpt-oss-120b", "qwen3.8-27b")


def _require_env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"environment variable {name} is not set")
    return value


class ClaudeCliBackend:
    def __init__(self, model="claude-sonnet-5-5", timeout_s=600):
        self.model = model
        self.timeout_s = timeout_s
        ISOLATED_CWD.mkdir(exist_ok=True)
        self._prompt_files = {}

    def _system_file(self, system_prompt):
        key = hash(system_prompt)
        if key not in self._prompt_files:
            f = ISOLATED_CWD / f"system-{abs(key)}.txt"
            f.write_text(system_prompt)
            self._prompt_files[key] = f
        return self._prompt_files[key]

    def complete(self, system_prompt, transcript_text):
        cmd = ["claude", "-p", "--model", self.model,
               "--system-prompt-file", str(self._system_file(system_prompt)),
               "--tools", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
               "--setting-sources", "", "--no-session-persistence", "--exclude-dynamic-system-prompt-sections",
               "--output-format", "json"]
        p = subprocess.run(cmd, input=transcript_text, capture_output=True, text=True,
                           timeout=self.timeout_s, cwd=ISOLATED_CWD)
        if p.returncode != 0:
            raise RuntimeError(f"claude cli failed: {p.stderr[-500:] or p.stdout[-500:]}")
        d = json.loads(p.stdout)
        if d.get("is_error"):
            raise RuntimeError(f"claude cli error: {str(d.get('result'))[:500]}")
        u = d.get("usage") or {}
        usage = {"input": u.get("input_tokens", 0), "cache_read": u.get("cache_read_input_tokens", 0),
                 "cache_write": u.get("cache_creation_input_tokens", 0), "output": u.get("output_tokens", 0),
                 "cost_usd_equiv": d.get("total_cost_usd"), "model": self.model}
        return d.get("result") or "", usage


class _Retry(Exception):
    pass


class OpenAICompatibleBackend:
    """Open-weight model behind vLLM's OpenAI-compatible API.

    Decoding is the provider default: no sampling parameters are sent, so vLLM applies the model's own
    generation_config.json. Reasoning stays server-side (reasoning parser); only the final content is returned.
    Retries cover cold starts (scale-to-zero) and transient 5xx; a 4xx is a real error.
    """

    def __init__(self, model, base_url, api_key, max_tokens=16384, timeout_s=900, retries=8):
        import httpx
        self.model, self.max_tokens, self.retries = model, max_tokens, retries
        self.http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s,
                                 headers={"Authorization": f"Bearer {api_key}"})

    def complete(self, system_prompt, transcript_text):
        import httpx
        body = {"model": self.model, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system_prompt},
                             {"role": "user", "content": transcript_text}]}
        body.update(stream=True, stream_options={"include_usage": True})
        err = None
        for attempt in range(self.retries):
            try:
                out = self._stream(body)
                if out is not None:
                    return out
                err = "empty stream"
            except _Retry as e:  # 5xx/404/408/429 before the first token: the replica is busy or still starting
                err = str(e)
            except httpx.TransportError as e:
                err = f"transport: {e}"
            time.sleep(min(30 * (attempt + 1), 180))
        raise RuntimeError(f"vllm {err}"[:300])

    def _stream(self, body):
        """Stream the completion so tokens keep the connection busy; an ingress may cut silent requests at its timeout.
        Same request and sampling as a plain completion; only the transport differs."""
        parts, finish, u = [], None, {}
        with self.http.stream("POST", "/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                text = r.read().decode(errors="replace")[:300]
                if r.status_code >= 500 or r.status_code in (404, 408, 429):
                    raise _Retry(f"{r.status_code}: {text}")
                raise RuntimeError(f"vllm {r.status_code}: {text}")
            for line in r.iter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                u = d.get("usage") or u
                for c in d.get("choices") or []:
                    parts.append((c.get("delta") or {}).get("content") or "")
                    finish = c.get("finish_reason") or finish
        if finish is None:
            return None  # the stream ended without a finish reason: treat as a dropped connection and retry
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        usage = {"input": u.get("prompt_tokens", 0) - cached, "cache_read": cached, "cache_write": 0,
                 "output": u.get("completion_tokens", 0), "cost_usd_equiv": None, "model": self.model,
                 "finish_reason": finish}
        return "".join(parts), usage


class AnthropicApiBackend:
    """Claude through the Messages API (official SDK). Provider defaults: no thinking/effort/sampling override.

    The system prompt is cached (it is identical across a condition's episodes). No refusal fallback is enabled:
    an answer from a different model would contaminate the cell, so a refusal is recorded as a run error.
    Cost uses list prices for claude-sonnet-5-5: $2 input, $10 output, $0.10 cache read, $2.50 cache write (5 min).

    Keys: if ANTHROPIC_API_KEY_FILE names a file with one key per line, the keys are used in order; when the current
    key's credit or usage limit runs out the backend moves to the next, and keys appended to the file while a batch
    runs are picked up. Same model and parameters on every key, so the switch does not change the cell. Without that
    variable the SDK reads ANTHROPIC_API_KEY.
    """
    PRICES = {"claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.50)}
    EXHAUSTED_CUES = ("credit balance", "usage limit", "spend limit", "billing")

    def __init__(self, model="claude-sonnet-5-5", max_tokens=16000):
        import anthropic
        if model not in self.PRICES:
            raise ValueError(f"no list price for {model}; add it to AnthropicApiBackend.PRICES")
        self.model, self.max_tokens = model, max_tokens
        pool = os.environ.get("ANTHROPIC_API_KEY_FILE", "").strip()
        self.pool = pathlib.Path(pool) if pool else None
        if self.pool is not None and not self.pool.is_file():
            raise FileNotFoundError(f"ANTHROPIC_API_KEY_FILE points to a missing file: {self.pool}")
        keys = self._pool_keys() if self.pool is not None else [None]
        if not keys:
            raise RuntimeError("ANTHROPIC_API_KEY_FILE holds no key")
        self.keys = keys
        self.clients = [anthropic.Anthropic(api_key=k) if k else anthropic.Anthropic() for k in keys]
        self.active, self._lock = 0, threading.Lock()

    def _pool_keys(self):
        return [k.strip() for k in self.pool.read_text().splitlines() if k.strip()]

    def _add_new_pool_keys(self):
        """Keys appended to the pool file while a batch runs are picked up when the loaded ones run out."""
        import anthropic
        if self.pool is None or not self.pool.exists():
            return
        for k in self._pool_keys():
            if k not in self.keys:
                self.keys.append(k)
                self.clients.append(anthropic.Anthropic(api_key=k))

    def _is_exhausted(self, e):
        import anthropic
        return (isinstance(e, (anthropic.BadRequestError, anthropic.PermissionDeniedError, anthropic.RateLimitError))
                and any(c in str(e).lower() for c in self.EXHAUSTED_CUES))

    def complete(self, system_prompt, transcript_text):
        while True:
            idx = self.active
            try:
                r = self.clients[idx].messages.create(
                    model=self.model, max_tokens=self.max_tokens,
                    system=[{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": transcript_text}])
                break
            except Exception as e:
                if not self._is_exhausted(e):
                    raise
                with self._lock:
                    if self.active == idx:
                        if idx + 1 >= len(self.clients):
                            self._add_new_pool_keys()
                        if idx + 1 >= len(self.clients):
                            raise RuntimeError(f"all {len(self.clients)} API keys exhausted: {str(e)[:200]}") from e
                        self.active = idx + 1
                        print(f"API key {idx + 1} exhausted; switching to key {idx + 2}", flush=True)
        if r.stop_reason == "refusal":
            raise RuntimeError(f"refusal: {getattr(r.stop_details, 'category', None)}")
        u = r.usage
        p_in, p_out, p_cr, p_cw = self.PRICES[self.model]
        cr, cw = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
        cost = (u.input_tokens * p_in + u.output_tokens * p_out + cr * p_cr + cw * p_cw) / 1e6
        usage = {"input": u.input_tokens, "cache_read": cr, "cache_write": cw, "output": u.output_tokens,
                 "cost_usd_equiv": round(cost, 6), "model": self.model, "api_key_index": idx}
        return "".join(b.text for b in r.content if b.type == "text"), usage


def make_backend(spec):
    """spec: 'api:<model>' (Claude API), 'cli:<model>' (Claude Code, dev/pilot), or an OPEN_WEIGHT name."""
    if spec in OPEN_WEIGHT:
        return OpenAICompatibleBackend(spec, _require_env("VLLM_BASE_URL"), _require_env("VLLM_API_KEY"))
    kind, _, model = spec.partition(":")
    if kind == "api":
        return AnthropicApiBackend(model)
    return ClaudeCliBackend(model if kind == "cli" else spec)
