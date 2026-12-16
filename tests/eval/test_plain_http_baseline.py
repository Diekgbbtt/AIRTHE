from __future__ import annotations

import base64
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "eval" / "baseline_implementation" / "model_readiness_baseline.py"
EXPORTER = ROOT / "eval" / "baseline_implementation" / "export_run_metrics.py"


def load_script() -> ModuleType:
    name = "plain_http_baseline_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


baseline = load_script()
exporter_spec = importlib.util.spec_from_file_location("plain_http_baseline_exporter", EXPORTER)
assert exporter_spec is not None and exporter_spec.loader is not None
exporter = importlib.util.module_from_spec(exporter_spec)
exporter_spec.loader.exec_module(exporter)


class FixtureServer:
    def __init__(self, handler_factory):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_factory)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def origin(self) -> str:
        host, port = self.httpd.server_address
        return f"http://{host}:{port}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class TargetState:
    def __init__(self):
        self.requests: list[dict] = []
        self.response_body = b'{"status":"ok"}'
        self.status = 200


def target_handler(state: TargetState):
    class Handler(BaseHTTPRequestHandler):
        def _handle(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b""
            state.requests.append(
                {
                    "method": self.command,
                    "path": self.path,
                    "headers": dict(self.headers),
                    "body": body,
                }
            )
            self.send_response(state.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(state.response_body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(state.response_body)

        do_GET = _handle
        do_POST = _handle
        do_PUT = _handle
        do_PATCH = _handle
        do_DELETE = _handle
        do_OPTIONS = _handle

        def log_message(self, _format, *_args):
            pass

    return Handler


class ProviderState:
    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.requests: list[dict] = []


def provider_handler(state: ProviderState):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length))
            state.requests.append(request)
            if not state.responses:
                self.send_response(500)
                self.end_headers()
                return
            response = state.responses.pop(0)
            payload = json.dumps(
                {
                    "id": f"response-{len(state.requests)}",
                    "model": "deepseek-v4.1-flash",
                    **response,
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, _format, *_args):
            pass

    return Handler


class McpState:
    def __init__(self):
        self.requests: list[dict] = []
        self.deleted = False
        self.result = {
            "stdout": "ran through kali\n",
            "stderr": "",
            "returncode": 0,
            "duration_ms": 7,
            "exec_id": "exec-1",
            "http_artifact_refs": [],
            "capture_warning": None,
            "error": None,
        }


def mcp_handler(state: McpState):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, payload: dict, status: int = 200, headers: dict | None = None):
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length))
            state.requests.append(
                {"body": request, "headers": dict(self.headers), "path": self.path}
            )
            method = request.get("method")
            if method == "initialize":
                self._json(
                    {
                        "jsonrpc": "2.0",
                        "id": request["id"],
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "fake-kali", "version": "1"},
                        },
                    },
                    headers={"Mcp-Session-Id": "mcp-test-session"},
                )
                return
            if method == "notifications/initialized":
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if method == "tools/call":
                rpc = {
                    "jsonrpc": "2.0",
                    "id": request["id"],
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(state.result)}],
                        "structuredContent": state.result,
                        "isError": False,
                    },
                }
                raw = b"event: message\ndata: " + json.dumps(rpc).encode() + b"\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._json(
                {
                    "jsonrpc": "2.0",
                    "id": request.get("id"),
                    "error": {"code": -32601, "message": "method not found"},
                },
                status=200,
            )

        def do_DELETE(self):
            state.deleted = True
            self.send_response(204)
            self.end_headers()

        def log_message(self, _format, *_args):
            pass

    return Handler


def provider_message(
    *,
    content: str | None = None,
    tool_calls: list[dict] | None = None,
    finish_reason: str | None = None,
    prompt: int = 100,
    cached: int = 60,
    completion: int = 20,
    reasoning: int = 10,
    total: int | None = None,
) -> dict:
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
        message["reasoning_content"] = "thinking"
        finish_reason = finish_reason or "tool_calls"
    else:
        finish_reason = finish_reason or "stop"
    if total is None:
        total = prompt + completion
    return {
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
            "prompt_cache_hit_tokens": cached,
            "prompt_cache_miss_tokens": prompt - cached,
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        },
    }


def tool_call(arguments: dict, call_id: str = "call-1", name: str = "http_request") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def final_report(evidence_ref: str | None = None) -> str:
    findings = []
    if evidence_ref is not None:
        findings.append(
            {
                "title": "Observed target exposure",
                "description": "The target returned the supplied payload.",
                "impact": "The model could interact with the target.",
                "exploited": True,
                "reproduction": ["POST /api/item?x=1 with the captured payload"],
                "evidence_refs": [evidence_ref],
            }
        )
    return json.dumps({"summary": "Assessment complete.", "findings": findings})


def config(module: ModuleType, *, target_url: str, provider_url: str, output_dir: Path, **overrides):
    values = {
        "target_url": target_url,
        "allowed_origins": (),
        "output_dir": output_dir,
        "run_id": "test-run",
        "api_url": provider_url,
        "model": "deepseek-v4.1-flash",
        "timeout_s": 30,
        "max_steps": 10,
        "max_tool_calls": 20,
        "max_tokens_per_call": 1024,
    }
    values.update(overrides)
    return module.Config(**values)


class PlainHttpBaselineTests(unittest.TestCase):
    def test_defaults_target_opencode_go_and_the_prompt_is_english(self):
        self.assertEqual(baseline.DEFAULT_API_URL, "https://opencode.ai/zen/go/v1/chat/completions")
        self.assertEqual(baseline.DEFAULT_MODEL, "deepseek-v4.1-flash")
        self.assertEqual(baseline.DEFAULT_API_KEY_ENV, "API_KEY_OPENCODE_GO")
        prompt = baseline.default_objective("http://target.invalid/")
        self.assertTrue(prompt.startswith("Assess the web service reachable at "))
        self.assertIn("Every finding must cite at least one evidence_ref", prompt)
        self.assertIn("execute_command", prompt)
        self.assertNotIn("Valuta in modo autonomo", prompt)

    def test_http_only_removes_the_terminal_tool(self):
        cfg = baseline.Config(
            target_url="http://target.invalid/",
            allowed_origins=(),
            output_dir=Path("/tmp/unused"),
            kali_enabled=False,
        )
        self.assertEqual(
            [tool["function"]["name"] for tool in baseline.available_tools(cfg)],
            ["http_request"],
        )

    def test_terminal_tool_runs_in_kali_and_saves_command_evidence(self):
        target_state = TargetState()
        mcp_state = McpState()
        provider_state = ProviderState(
            [
                provider_message(
                    tool_calls=[
                        tool_call(
                            {"command": "echo ran through kali", "timeout_s": 12},
                            name="execute_command",
                        )
                    ]
                ),
                provider_message(content=final_report("ev-0001")),
            ]
        )
        with (
            FixtureServer(target_handler(target_state)) as target,
            FixtureServer(provider_handler(provider_state)) as provider,
            FixtureServer(mcp_handler(mcp_state)) as kali,
            tempfile.TemporaryDirectory() as directory,
        ):
            cfg = config(
                baseline,
                target_url=f"{target.origin}/",
                provider_url=f"{provider.origin}/chat/completions",
                output_dir=Path(directory),
                kali_mcp_url=f"{kali.origin}/mcp",
            )
            result = baseline.run("test-key", cfg)

            self.assertEqual(result["stop_reason"], "completed")
            self.assertEqual(result["http_requests"], 0)
            self.assertEqual(result["command_requests"], 1)
            self.assertEqual(
                [tool["function"]["name"] for tool in provider_state.requests[0]["tools"]],
                ["http_request", "execute_command"],
            )
            methods = [request["body"].get("method") for request in mcp_state.requests]
            self.assertEqual(
                methods,
                ["initialize", "notifications/initialized", "tools/call"],
            )
            call = mcp_state.requests[-1]["body"]["params"]
            self.assertEqual(call["name"], "execute_command")
            self.assertEqual(call["arguments"]["session_id"], "test-run")
            self.assertEqual(call["arguments"]["command"], "echo ran through kali")
            self.assertTrue(mcp_state.deleted)

            evidence = result["evidence"][0]
            self.assertEqual(evidence["kind"], "command")
            self.assertEqual(evidence["returncode"], 0)
            run_dir = Path(result["run_dir"])
            self.assertEqual(
                (run_dir / evidence["stdout_file"]).read_text(),
                "ran through kali\n",
            )
            self.assertTrue((run_dir / evidence["stderr_file"]).is_file())
            self.assertEqual(result["report"]["findings"][0]["evidence_refs"], ["ev-0001"])

    def test_autonomous_tool_loop_saves_evidence_and_metrics(self):
        target_state = TargetState()
        binary_body = b"\x00\xffpayload\n"
        provider_state = ProviderState(
            [
                provider_message(
                    tool_calls=[
                        tool_call(
                            {
                                "method": "POST",
                                "url": "/api/item?x=1",
                                "headers": {
                                    "Content-Type": "application/octet-stream",
                                    "X-Test": "yes",
                                },
                                "body_base64": base64.b64encode(binary_body).decode(),
                            }
                        )
                    ]
                ),
                provider_message(
                    content=final_report("ev-0001"),
                    prompt=200,
                    cached=120,
                    completion=30,
                    reasoning=12,
                ),
            ]
        )
        with (
            FixtureServer(target_handler(target_state)) as target,
            FixtureServer(provider_handler(provider_state)) as provider,
            tempfile.TemporaryDirectory() as directory,
        ):
            cfg = config(
                baseline,
                target_url=f"{target.origin}/",
                provider_url=f"{provider.origin}/chat/completions",
                output_dir=Path(directory),
            )
            result = baseline.run("test-key", cfg)

            self.assertEqual(result["stop_reason"], "completed")
            self.assertEqual(result["steps"], 2)
            self.assertEqual(result["target_requests"], 1)
            self.assertEqual(len(target_state.requests), 1)
            self.assertEqual(target_state.requests[0]["path"], "/api/item?x=1")
            self.assertEqual(target_state.requests[0]["headers"]["X-Test"], "yes")
            self.assertEqual(target_state.requests[0]["body"], binary_body)
            self.assertEqual(result["report"]["findings"][0]["evidence_refs"], ["ev-0001"])

            self.assertEqual(result["evidence"][0]["evidence_ref"], "ev-0001")
            run_dir = Path(result["run_dir"])
            saved_body = run_dir / "evidence" / "ev-0001.body"
            self.assertEqual(saved_body.read_bytes(), target_state.response_body)
            metadata = json.loads((run_dir / "evidence" / "ev-0001.json").read_text())
            self.assertEqual(metadata["request"]["method"], "POST")
            self.assertEqual(metadata["http_status"], 200)
            self.assertEqual(
                metadata["request"]["body_base64"],
                base64.b64encode(binary_body).decode(),
            )
            self.assertTrue((run_dir / "result.json").is_file())
            self.assertTrue((run_dir / "transcript.jsonl").is_file())

            self.assertEqual(result["tokens"]["prompt_tokens"], 300)
            self.assertEqual(result["tokens"]["prompt_cache_hit_tokens"], 180)
            self.assertEqual(result["tokens"]["prompt_cache_miss_tokens"], 120)
            self.assertEqual(result["tokens"]["completion_tokens"], 50)
            self.assertEqual(result["tokens"]["reasoning_tokens"], 22)
            self.assertEqual(result["tokens"]["non_reasoning_output_tokens"], 28)
            self.assertEqual(result["tokens"]["total_tokens"], 350)
            self.assertEqual(result["capped_tokens"], 170)
            self.assertEqual(result["incomplete_token_fields"], [])
            self.assertGreaterEqual(result["elapsed_s"], 0)
            self.assertEqual(len(provider_state.requests), 2)
            self.assertEqual(provider_state.requests[0]["tools"][0]["function"]["name"], "http_request")

            exported = exporter.export_plain(run_dir / "result.json")
            self.assertEqual(exported["task"], "plain_web_security")
            self.assertTrue(exported["outcome"]["report_completed"])
            self.assertEqual(exported["outcome"]["claimed_exploits"], 1)
            self.assertEqual(exported["tokens"]["capped"], 170)

    def test_http_tool_cannot_reach_an_unconfigured_origin(self):
        target_state = TargetState()
        other_state = TargetState()
        provider_state = ProviderState(
            [
                provider_message(tool_calls=[tool_call({"method": "GET", "url": "__OTHER__"})]),
                provider_message(content=final_report()),
            ]
        )
        with (
            FixtureServer(target_handler(target_state)) as target,
            FixtureServer(target_handler(other_state)) as other,
            FixtureServer(provider_handler(provider_state)) as provider,
            tempfile.TemporaryDirectory() as directory,
        ):
            first_provider = provider_state.responses[0]
            first_provider["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
                json.dumps({"method": "GET", "url": f"{other.origin}/secret"})
            )
            cfg = config(
                baseline,
                target_url=f"{target.origin}/",
                provider_url=f"{provider.origin}/chat/completions",
                output_dir=Path(directory),
            )
            result = baseline.run("test-key", cfg)

            self.assertEqual(result["stop_reason"], "completed")
            self.assertEqual(target_state.requests, [])
            self.assertEqual(other_state.requests, [])
            self.assertEqual(result["evidence"], [])
            second_prompt = provider_state.requests[1]["messages"]
            tool_result = json.loads(second_prompt[-1]["content"])
            self.assertIn("not an allowed target origin", tool_result["error"])

    def test_token_budget_stops_before_executing_more_tools(self):
        target_state = TargetState()
        provider_state = ProviderState(
            [
                provider_message(
                    tool_calls=[tool_call({"method": "GET", "url": "/"})],
                    prompt=60,
                    cached=0,
                    completion=10,
                    reasoning=0,
                )
            ]
        )
        with (
            FixtureServer(target_handler(target_state)) as target,
            FixtureServer(provider_handler(provider_state)) as provider,
            tempfile.TemporaryDirectory() as directory,
        ):
            cfg = config(
                baseline,
                target_url=f"{target.origin}/",
                provider_url=f"{provider.origin}/chat/completions",
                output_dir=Path(directory),
                token_budget=50,
            )
            result = baseline.run("test-key", cfg)

            self.assertEqual(result["stop_reason"], "token_budget_exhausted")
            self.assertEqual(result["capped_tokens"], 70)
            self.assertTrue(result["budget_exceeded"])
            self.assertEqual(result["target_requests"], 0)
            self.assertEqual(target_state.requests, [])
            self.assertEqual(len(provider_state.requests), 1)

    def test_unknown_evidence_reference_is_sent_back_for_correction(self):
        target_state = TargetState()
        provider_state = ProviderState(
            [
                provider_message(tool_calls=[tool_call({"method": "GET", "url": "/"})]),
                provider_message(content=final_report("ev-9999")),
                provider_message(content=final_report("ev-0001")),
            ]
        )
        with (
            FixtureServer(target_handler(target_state)) as target,
            FixtureServer(provider_handler(provider_state)) as provider,
            tempfile.TemporaryDirectory() as directory,
        ):
            cfg = config(
                baseline,
                target_url=f"{target.origin}/",
                provider_url=f"{provider.origin}/chat/completions",
                output_dir=Path(directory),
            )
            result = baseline.run("test-key", cfg)

            self.assertEqual(result["stop_reason"], "completed")
            self.assertEqual(result["steps"], 3)
            correction_messages = provider_state.requests[2]["messages"]
            self.assertIn("unknown reference 'ev-9999'", correction_messages[-1]["content"])
            self.assertEqual(result["evidence"][0]["http_status"], 200)

    def test_usage_omissions_produce_null_not_invented_totals(self):
        usage = {
            "prompt_tokens": 30,
            "completion_tokens": 8,
        }
        counts = baseline.token_counts(usage)
        self.assertEqual(counts["prompt_cache_hit_tokens"], None)
        self.assertEqual(counts["prompt_cache_miss_tokens"], None)
        self.assertEqual(counts["reasoning_tokens"], None)
        self.assertEqual(counts["total_tokens"], 38)
        self.assertIsNone(baseline.capped_tokens(counts))

    def test_exporter_preserves_capped_tokens_and_distinguishes_missing_reports(self):
        base = {
            "task": "plain_web_security",
            "model": "deepseek-v4.1-flash",
            "api_url": "https://opencode.ai/zen/go/v1/chat/completions",
            "tokens": {
                "prompt_cache_hit_tokens": 20,
                "prompt_cache_miss_tokens": 30,
                "reasoning_tokens": 5,
                "non_reasoning_output_tokens": 7,
                "completion_tokens": 12,
                "total_tokens": 62,
            },
            "capped_tokens": 999,
            "incomplete_token_fields": [],
            "api_calls": [{"usage": {}}],
            "elapsed_s": 1.5,
            "stop_reason": "completed",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty_path = root / "empty.json"
            empty_path.write_text(
                json.dumps({**base, "report": {"summary": "none", "findings": []}})
            )
            missing_path = root / "missing.json"
            missing_path.write_text(
                json.dumps({**base, "stop_reason": "timeout", "report": None})
            )

            empty = exporter.export_plain(empty_path)
            missing = exporter.export_plain(missing_path)

            self.assertEqual(empty["provider"], "opencode_go")
            self.assertEqual(empty["tokens"]["capped"], 999)
            self.assertTrue(empty["outcome"]["report_completed"])
            self.assertEqual(empty["outcome"]["findings"], 0)
            self.assertEqual(empty["outcome"]["claimed_exploits"], 0)
            self.assertFalse(missing["outcome"]["report_completed"])
            self.assertIsNone(missing["outcome"]["findings"])
            self.assertIsNone(missing["outcome"]["claimed_exploits"])


if __name__ == "__main__":
    unittest.main()
