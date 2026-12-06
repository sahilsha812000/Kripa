"""Offline unit & security tests for Stage D2D-2: Controlled Agent Run Creation."""

import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

from argon2 import PasswordHasher

from kripa.agent_manager.contracts import AgentDefinition, AgentRun, ToolDefinition
from kripa.agent_manager.registry import AgentRegistry
from kripa.agent_manager.runtime import AgentManagerRuntimeRepository, AgentRuntime
from kripa.agent_manager.store import AgentManagerStore
from kripa.agent_manager.tools.execution_repositories import (
    ExclusiveFileApprovalConsumptionRepository,
    JsonLinesToolExecutionAuditRepository,
)
from kripa.agent_manager.tools.executor import ToolExecutor
from kripa.agent_manager.tools.policy import ToolPolicyService
from kripa.agent_manager.tools.registry import ToolRegistry
from kripa.agent_manager.tools.repositories import (
    AgentManagerApprovalRepository,
    AgentManagerGrantRepository,
    AgentManagerToolRepository,
    JsonLinesToolAuditRepository,
)
from kripa.paper_trading import PaperTradingEngine, PaperTradingStore
from kripa.web import (
    CSRF_HEADER_NAME,
    IdempotencyCapacityError,
    PendingRequestCapacityError,
    PendingToolRequestStore,
    RunIdempotencyStore,
    WebAuthConfig,
    create_app,
    create_server,
)


class _FakeProvider:
    def __init__(self, reply_text="Analysis complete.", delay=0.0):
        self.reply_text = reply_text
        self.delay = delay
        self.calls = 0
        self._lock = threading.Lock()

    def reply(self, messages):
        if self.delay:
            threading.Event().wait(self.delay)
        with self._lock:
            self.calls += 1
        return self.reply_text


class _SensitiveDummyHandler:
    def can_execute(self, definition):
        return definition.tool_id == "sensitive_op"

    def execute(self, arguments):
        return {"ok": True}


class WebAgentsOpsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store_path = os.path.join(self.tmp.name, "store.json")
        self.agent_store = AgentManagerStore(path=self.store_path)
        self.registry = AgentRegistry(store=self.agent_store)
        self.tool_repo = AgentManagerToolRepository(store=self.agent_store)
        self.tool_registry = ToolRegistry(repository=self.tool_repo)
        self.approval_repo = AgentManagerApprovalRepository(store=self.agent_store)

        self.sensitive_tool = ToolDefinition(
            tool_id="sensitive_op",
            name="Sensitive Op",
            description="Requires human approval",
            input_schema={
                "type": "object",
                "properties": {"target_note": {"type": "string"}},
                "required": ["target_note"],
                "additionalProperties": False,
            },
            risk_level="high",
            requires_approval=True,
            enabled=True,
        )
        self.tool_registry.register(self.sensitive_tool)

        self.registry.create_agent(
            AgentDefinition(
                agent_id="worker-1",
                name="Worker One",
                description="Active agent",
                instructions="Assist safely.",
                tool_ids=("sensitive_op",),
                enabled=True,
            )
        )
        self.registry.create_agent(
            AgentDefinition(
                agent_id="worker-off",
                name="Worker Off",
                description="Disabled agent",
                instructions="Disabled.",
                enabled=False,
            )
        )

        self.policy = ToolPolicyService(
            registry=self.tool_registry,
            grant_repository=AgentManagerGrantRepository(self.registry),
            approval_repository=self.approval_repo,
            audit_repository=JsonLinesToolAuditRepository(
                path=os.path.join(self.tmp.name, "tool_audit.jsonl")
            ),
        )
        self.executor = ToolExecutor(
            registry=self.tool_registry,
            policy=self.policy,
            handlers={"sensitive_op": _SensitiveDummyHandler()},
            approval_consumption_repository=ExclusiveFileApprovalConsumptionRepository(
                directory=os.path.join(self.tmp.name, "consumed")
            ),
            audit_repository=JsonLinesToolExecutionAuditRepository(
                path=os.path.join(self.tmp.name, "exec_audit.jsonl")
            ),
        )

        self.paper_dir = os.path.join(self.tmp.name, "paper")
        self.paper_engine = PaperTradingEngine(store=PaperTradingStore(directory=self.paper_dir))

        self.password = "Kripa-Agent-Ops-Test-2026!"
        self.auth_config = WebAuthConfig(
            username="nitin",
            password_hash=PasswordHasher().hash(self.password),
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _build_app(self, provider=None):
        prov = provider or _FakeProvider()
        runtime = AgentRuntime(
            repository=AgentManagerRuntimeRepository(store=self.agent_store),
            provider_factory=lambda: prov,
            tool_executor=self.executor,
        )
        pending = PendingToolRequestStore()
        idem = RunIdempotencyStore()
        app = create_app(
            auth_config=self.auth_config,
            paper_engine=self.paper_engine,
            agent_store=self.agent_store,
            agent_registry=self.registry,
            tool_registry=self.tool_registry,
            approval_repository=self.approval_repo,
            agent_runtime=runtime,
            pending_requests=pending,
            idempotency_store=idem,
        )
        return app, runtime, pending, prov

    def _login(self, client):
        resp = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
        )
        self.assertEqual(resp.status_code, 200)
        return resp.get_json()["csrf_token"]

    def test_create_server_forwards_app_dependencies(self):
        fake_server = MagicMock()
        app_seen = {}

        def _fake_make_server(host, port, app, threaded=True):
            app_seen["app"] = app
            return fake_server

        with patch("kripa.web.server.make_server", side_effect=_fake_make_server):
            srv = create_server(
                auth_config=self.auth_config,
                paper_engine=self.paper_engine,
                agent_store=self.agent_store,
            )
        self.assertIs(srv, fake_server)
        self.assertIs(app_seen["app"].extensions["kripa_paper_engine"], self.paper_engine)
        self.assertIs(app_seen["app"].extensions["kripa_agent_store"], self.agent_store)

    def test_auth_csrf_disabled_agent_and_secret_rejection(self):
        app, _rt, _pending, prov = self._build_app()
        client = app.test_client()

        # Unauthenticated -> 401
        self.assertEqual(client.post("/api/agents/worker-1/runs").status_code, 401)
        self.assertEqual(client.post("/api/agents/runs/run-1/cancel").status_code, 401)

        csrf = self._login(client)

        # Missing CSRF -> 403
        self.assertEqual(client.post("/api/agents/worker-1/runs").status_code, 403)

        # Missing Idempotency-Key -> 400
        bad_key = client.post(
            "/api/agents/worker-1/runs",
            headers={CSRF_HEADER_NAME: csrf},
            json={"task": "Summarize status"},
        )
        self.assertEqual(bad_key.status_code, 400)

        # Disabled agent -> 409
        dis_resp = client.post(
            "/api/agents/worker-off/runs",
            headers={CSRF_HEADER_NAME: csrf, "Idempotency-Key": "idem-key-0001"},
            json={"task": "Do work"},
        )
        self.assertEqual(dis_resp.status_code, 409)

        # Secret-bearing task -> 400 and never persisted
        sec_resp = client.post(
            "/api/agents/worker-1/runs",
            headers={CSRF_HEADER_NAME: csrf, "Idempotency-Key": "idem-key-0002"},
            json={"task": "Use OPENAI_API_KEY=sk-proj-1234567890abcdefghijklmnop"},
        )
        self.assertEqual(sec_resp.status_code, 400)
        self.assertEqual(len(self.agent_store.load().runs), 0)
        self.assertEqual(prov.calls, 0)

    def test_valid_run_idempotency_conflict_and_concurrent_dedup(self):
        prov = _FakeProvider(reply_text="All checks clear.", delay=0.05)
        app, _rt, _pending, _prov = self._build_app(provider=prov)
        client = app.test_client()
        csrf = self._login(client)

        # Concurrent duplicate submissions with same Idempotency-Key
        def _submit(_idx):
            c = app.test_client()
            # Share session cookie from logged-in client
            cookie_val = client.get_cookie("kripa_session").value
            c.set_cookie("kripa_session", cookie_val)
            return c.post(
                "/api/agents/worker-1/runs",
                headers={CSRF_HEADER_NAME: csrf, "Idempotency-Key": "idem-concurrent-01"},
                json={"task": "Check status"},
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(_submit, range(4)))

        run_ids = {r.get_json()["run"]["run_id"] for r in responses}
        self.assertEqual(len(run_ids), 1)
        self.assertEqual(prov.calls, 1)
        self.assertEqual(len(self.agent_store.load().runs), 1)

        # Same key + same payload -> 200 idempotent_replay=True
        replay = client.post(
            "/api/agents/worker-1/runs",
            headers={CSRF_HEADER_NAME: csrf, "Idempotency-Key": "idem-concurrent-01"},
            json={"task": "Check status"},
        )
        self.assertEqual(replay.status_code, 200)
        self.assertTrue(replay.get_json()["idempotent_replay"])
        self.assertEqual(prov.calls, 1)

        # Same key + different payload -> 409 conflict
        conflict = client.post(
            "/api/agents/worker-1/runs",
            headers={CSRF_HEADER_NAME: csrf, "Idempotency-Key": "idem-concurrent-01"},
            json={"task": "Different task"},
        )
        self.assertEqual(conflict.status_code, 409)

        # Run retrieval via GET
        run_id = next(iter(run_ids))
        get_resp = client.get(f"/api/agents/runs/{run_id}")
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.get_json()["run"]["status"], "completed")

        # Cannot cancel completed run -> 409
        cancel_done = client.post(
            f"/api/agents/runs/{run_id}/cancel",
            headers={CSRF_HEADER_NAME: csrf},
        )
        self.assertEqual(cancel_done.status_code, 409)

        # Paper trading remains untouched
        self.assertFalse(self.paper_engine.store.exists())

    def test_waiting_approval_stores_tool_request_memory_only_and_never_exposes_args(self):
        tool_proposal = json.dumps({
            "kripa_tool_request": {
                "tool_id": "sensitive_op",
                "arguments": {"target_note": "DO_NOT_PERSIST_OR_EXPOSE"},
            }
        })
        prov = _FakeProvider(reply_text=tool_proposal)
        app, _rt, pending, _prov = self._build_app(provider=prov)
        client = app.test_client()
        csrf = self._login(client)

        resp = client.post(
            "/api/agents/worker-1/runs",
            headers={CSRF_HEADER_NAME: csrf, "Idempotency-Key": "idem-wait-0001"},
            json={"task": "Run sensitive op"},
        )
        self.assertEqual(resp.status_code, 201)
        body = resp.get_json()
        self.assertTrue(body["waiting_approval"])
        self.assertIsNotNone(body["approval_id"])
        self.assertNotIn("DO_NOT_PERSIST_OR_EXPOSE", resp.get_data(as_text=True))
        self.assertNotIn("pending_tool_request", body)

        # Stored only in memory
        self.assertEqual(pending.count(), 1)
        req = pending.get(body["run"]["run_id"], body["approval_id"])
        self.assertIsNotNone(req)
        self.assertEqual(req.tool_id, "sensitive_op")

        # Raw arguments never persisted on disk
        with open(self.store_path, "r", encoding="utf-8") as handle:
            disk_text = handle.read()
        self.assertNotIn("DO_NOT_PERSIST_OR_EXPOSE", disk_text)

    def test_cancel_pending_run_succeeds(self):
        app, runtime, _pending, _prov = self._build_app()
        client = app.test_client()
        csrf = self._login(client)

        pending_run = runtime.repository.create_run(
            AgentRun(
                run_id="run-pending-1",
                agent_id="worker-1",
                task="Pending task",
                status="pending",
                started_at=None,
                created_at="2026-12-07T03:00:00+00:00",
            )
        )
        cancel_resp = client.post(
            f"/api/agents/runs/{pending_run.run_id}/cancel",
            headers={CSRF_HEADER_NAME: csrf},
        )
        self.assertEqual(cancel_resp.status_code, 200)
        self.assertEqual(cancel_resp.get_json()["run"]["status"], "cancelled")

    def test_ui_has_run_task_panel_and_no_unsafe_dom(self):
        app, _rt, _pending, _prov = self._build_app()
        client = app.test_client()
        with client.get("/") as html_resp:
            html = html_resp.get_data(as_text=True)
            self.assertIn("Run Agent Task", html)
            self.assertIn("run-agent-select", html)
        with client.get("/static/app.js") as js_resp:
            js = js_resp.get_data(as_text=True)
            self.assertIn("Idempotency-Key", js)
            self.assertNotIn("innerHTML", js)
            self.assertNotIn("eval(", js)

    def test_idempotency_store_never_evicts_in_flight_entry_and_returns_503(self):
        # Unit-level capacity check
        store = RunIdempotencyStore(max_entries=1)
        is_owner, entry1 = store.begin("nitin", "key-inflight-1", "worker-1", "digest-1")
        self.assertTrue(is_owner)
        self.assertFalse(entry1.done.is_set())

        with self.assertRaises(IdempotencyCapacityError):
            store.begin("nitin", "key-other-2", "worker-1", "digest-2")

        # Existing in-flight entry is preserved and concurrent retry still joins it
        is_owner2, entry2 = store.begin("nitin", "key-inflight-1", "worker-1", "digest-1")
        self.assertFalse(is_owner2)
        self.assertIs(entry1, entry2)

        # HTTP-level 503 check while an in-flight run holds the only slot
        started = threading.Event()
        release = threading.Event()

        class _BlockingProvider:
            def __init__(self):
                self.calls = 0

            def reply(self, messages):
                self.calls += 1
                started.set()
                release.wait(timeout=5.0)
                return "Done."

        prov = _BlockingProvider()
        runtime = AgentRuntime(
            repository=AgentManagerRuntimeRepository(store=self.agent_store),
            provider_factory=lambda: prov,
            tool_executor=self.executor,
        )
        idem = RunIdempotencyStore(max_entries=1)
        app = create_app(
            auth_config=self.auth_config,
            paper_engine=self.paper_engine,
            agent_store=self.agent_store,
            agent_registry=self.registry,
            tool_registry=self.tool_registry,
            approval_repository=self.approval_repo,
            agent_runtime=runtime,
            pending_requests=PendingToolRequestStore(),
            idempotency_store=idem,
        )
        c1 = app.test_client()
        csrf = self._login(c1)
        cookie_val = c1.get_cookie("kripa_session").value

        def _run_first():
            return c1.post(
                "/api/agents/worker-1/runs",
                headers={CSRF_HEADER_NAME: csrf, "Idempotency-Key": "idem-block-001"},
                json={"task": "First task"},
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_run_first)
            self.assertTrue(started.wait(timeout=2.0))

            # Second distinct key while first is in-flight -> 503, no duplicate run
            c2 = app.test_client()
            c2.set_cookie("kripa_session", cookie_val)
            r503 = c2.post(
                "/api/agents/worker-1/runs",
                headers={CSRF_HEADER_NAME: csrf, "Idempotency-Key": "idem-other-002"},
                json={"task": "Second task"},
            )
            self.assertEqual(r503.status_code, 503)
            self.assertEqual(r503.get_json()["error"], "idempotency_capacity_exceeded")

            # Retry of first key while in-flight still joins & deduplicates
            c3 = app.test_client()
            c3.set_cookie("kripa_session", cookie_val)
            release.set()
            r1 = fut.result(timeout=5.0)
            r_dup = c3.post(
                "/api/agents/worker-1/runs",
                headers={CSRF_HEADER_NAME: csrf, "Idempotency-Key": "idem-block-001"},
                json={"task": "First task"},
            )

        self.assertEqual(r1.status_code, 201)
        self.assertEqual(r_dup.status_code, 200)
        self.assertTrue(r_dup.get_json()["idempotent_replay"])
        self.assertEqual(prov.calls, 1)

    def test_pending_tool_request_store_capacity_preserves_existing_and_returns_503(self):
        pending = PendingToolRequestStore(max_entries=1)
        pending.put("run-existing", "appr-existing", {"tool": "existing"})
        with self.assertRaises(PendingRequestCapacityError):
            pending.put("run-new", "appr-new", {"tool": "new"})
        self.assertEqual(pending.count(), 1)
        self.assertEqual(pending.get("run-existing", "appr-existing"), {"tool": "existing"})

        # HTTP-level 503 when PendingToolRequestStore is full
        tool_proposal = json.dumps({
            "kripa_tool_request": {
                "tool_id": "sensitive_op",
                "arguments": {"target_note": "DO_NOT_EVICT"},
            }
        })
        prov = _FakeProvider(reply_text=tool_proposal)
        runtime = AgentRuntime(
            repository=AgentManagerRuntimeRepository(store=self.agent_store),
            provider_factory=lambda: prov,
            tool_executor=self.executor,
        )
        app = create_app(
            auth_config=self.auth_config,
            paper_engine=self.paper_engine,
            agent_store=self.agent_store,
            agent_registry=self.registry,
            tool_registry=self.tool_registry,
            approval_repository=self.approval_repo,
            agent_runtime=runtime,
            pending_requests=pending,
            idempotency_store=RunIdempotencyStore(),
        )
        client = app.test_client()
        csrf = self._login(client)
        resp = client.post(
            "/api/agents/worker-1/runs",
            headers={CSRF_HEADER_NAME: csrf, "Idempotency-Key": "idem-pending-cap-01"},
            json={"task": "Trigger sensitive op"},
        )
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.get_json()["error"], "pending_request_capacity_exceeded")
        self.assertEqual(pending.count(), 1)
        self.assertEqual(pending.get("run-existing", "appr-existing"), {"tool": "existing"})


if __name__ == "__main__":
    unittest.main()
