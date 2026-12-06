"""Offline unit & security tests for Stage D2C: Read-Only Agent Manager API & UI."""

import os
import tempfile
import unittest

from argon2 import PasswordHasher

from kripa.agent_manager.contracts import (
    AgentDefinition,
    AgentRun,
    Approval,
    SkillDefinition,
    ToolDefinition,
)
from kripa.agent_manager.registry import AgentRegistry
from kripa.agent_manager.skills.manager import SkillManager
from kripa.agent_manager.store import AgentManagerStore
from kripa.agent_manager.tools.registry import ToolRegistry
from kripa.agent_manager.tools.repositories import (
    AgentManagerApprovalRepository,
    AgentManagerToolRepository,
)
from kripa.web import CSRF_HEADER_NAME, WebAuthConfig, create_app


class WebAgentsApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store_path = os.path.join(self.tmp.name, "store.json")
        self.agent_store = AgentManagerStore(path=self.store_path)
        self.registry = AgentRegistry(store=self.agent_store)
        self.skill_mgr = SkillManager(store=self.agent_store)
        self.tool_repo = AgentManagerToolRepository(store=self.agent_store)
        self.tool_registry = ToolRegistry(repository=self.tool_repo)
        self.approval_repo = AgentManagerApprovalRepository(store=self.agent_store)

        # Seed isolated Agent Manager records
        skill = SkillDefinition(
            skill_id="skill-alpha",
            name="Alpha Skill",
            description="Safe analysis skill",
            version="1.0.0",
            instructions="SECRET_PROMPT_INSTRUCTIONS_SHOULD_NOT_LEAK",
            source="local",
            enabled=True,
            metadata={"human_digest_confirmation": True},
        )
        tool = ToolDefinition(
            tool_id="utc_time",
            name="UTC Time",
            description="Read system clock",
            input_schema={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            risk_level="low",
            requires_approval=False,
            enabled=True,
        )
        agent = AgentDefinition(
            agent_id="analyst-1",
            name="Analyst One",
            description="Reads market summaries",
            instructions="Analyze concisely.",
            model_preferences=("gemini",),
            skill_ids=("skill-alpha",),
            tool_ids=("utc_time",),
            enabled=True,
        )
        run = AgentRun(
            run_id="run-1001",
            agent_id="analyst-1",
            task="Check UTC time",
            status="completed",
            created_at="2026-12-07T03:00:00+00:00",
            started_at="2026-12-07T03:00:01+00:00",
            completed_at="2026-12-07T03:00:02+00:00",
            result_summary="Task completed; response returned to caller.",
            metadata={"executed_tool_id": "utc_time"},
        )
        approval = Approval(
            approval_id="appr-2001",
            run_id="run-1001",
            action="execute_tool",
            action_digest="a" * 64,
            status="pending",
            requested_at="2026-12-07T03:00:00+00:00",
            expires_at="2026-12-07T04:00:00+00:00",
            agent_id="analyst-1",
            tool_id="utc_time",
            arguments_digest="b" * 64,
            rationale="Needs approval",
        )
        self.registry.create_agent(agent)
        self.tool_registry.register(tool)
        self.approval_repo.save_approval(approval)
        self.agent_store.upsert("skills", skill)
        self.agent_store.upsert("runs", run)

        self.password = "Kripa-Agent-UI-Test-2026!"
        self.auth_config = WebAuthConfig(
            username="nitin",
            password_hash=PasswordHasher().hash(self.password),
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _build_client(self):
        app = create_app(
            auth_config=self.auth_config,
            agent_store=self.agent_store,
            agent_registry=self.registry,
            skill_manager=self.skill_mgr,
            tool_registry=self.tool_registry,
            approval_repository=self.approval_repo,
        )
        return app.test_client()

    def _login(self, client):
        resp = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
        )
        self.assertEqual(resp.status_code, 200)
        return resp.get_json()["csrf_token"]

    def test_agent_endpoints_require_authentication_and_are_read_only(self):
        client = self._build_client()
        paths = (
            "/api/agents/overview",
            "/api/agents",
            "/api/agents/analyst-1",
            "/api/agents/skills",
            "/api/agents/tools",
            "/api/agents/runs",
            "/api/agents/runs/run-1001",
            "/api/agents/approvals",
        )
        for path in paths:
            self.assertEqual(client.get(path).status_code, 401)
            self.assertEqual(client.post(path).status_code, 401)

        csrf = self._login(client)
        for path in ("/api/agents", "/api/agents/skills", "/api/agents/tools", "/api/agents/runs", "/api/agents/approvals"):
            for method in ("post", "put", "patch", "delete"):
                resp = getattr(client, method)(path, headers={CSRF_HEADER_NAME: csrf})
                self.assertEqual(resp.status_code, 405)

    def test_agent_endpoints_return_expected_safe_data(self):
        client = self._build_client()
        self._login(client)

        ov = client.get("/api/agents/overview").get_json()
        self.assertEqual(ov["total_agents"], 1)
        self.assertEqual(ov["enabled_agents"], 1)
        self.assertEqual(ov["total_skills"], 1)
        self.assertEqual(ov["total_tools"], 1)
        self.assertEqual(ov["total_runs"], 1)
        self.assertEqual(ov["pending_approvals"], 1)
        self.assertTrue(ov["read_only"])

        agents_resp = client.get("/api/agents").get_json()
        self.assertEqual(agents_resp["count"], 1)
        self.assertEqual(agents_resp["agents"][0]["agent_id"], "analyst-1")

        detail_resp = client.get("/api/agents/analyst-1").get_json()["agent"]
        self.assertEqual(detail_resp["assigned_skills"][0]["skill_id"], "skill-alpha")
        self.assertEqual(detail_resp["granted_tools"][0]["tool_id"], "utc_time")

        self.assertEqual(client.get("/api/agents/missing-id").status_code, 404)
        self.assertEqual(client.get("/api/agents/invalid id!").status_code, 400)

        # Skills never leak raw skill instructions
        skills_resp = client.get("/api/agents/skills")
        self.assertEqual(skills_resp.status_code, 200)
        self.assertNotIn("SECRET_PROMPT_INSTRUCTIONS_SHOULD_NOT_LEAK", skills_resp.get_data(as_text=True))
        self.assertTrue(skills_resp.get_json()["skills"][0]["approved"])
        self.assertEqual(skills_resp.get_json()["skills"][0]["assigned_agent_ids"], ["analyst-1"])

        tools_resp = client.get("/api/agents/tools").get_json()
        self.assertEqual(tools_resp["tools"][0]["tool_id"], "utc_time")
        self.assertEqual(tools_resp["tools"][0]["granted_agent_ids"], ["analyst-1"])

        runs_resp = client.get("/api/agents/runs?agent_id=analyst-1&limit=5").get_json()
        self.assertEqual(runs_resp["count"], 1)
        self.assertEqual(runs_resp["runs"][0]["executed_tool_id"], "utc_time")
        self.assertEqual(client.get("/api/agents/runs/run-1001").status_code, 200)
        self.assertEqual(client.get("/api/agents/runs/nonexistent").status_code, 404)

        appr_resp = client.get("/api/agents/approvals").get_json()
        self.assertEqual(appr_resp["count"], 1)
        self.assertEqual(appr_resp["approvals"][0]["status"], "pending")

    def test_dashboard_ui_includes_read_only_agent_manager_without_exec_controls(self):
        client = self._build_client()
        with client.get("/") as html_resp:
            html = html_resp.get_data(as_text=True)
            self.assertIn("Agent Manager", html)
            self.assertIn("Approval Queue", html)

        with client.get("/static/app.js") as js_resp:
            js = js_resp.get_data(as_text=True)
            self.assertIn("/api/agents/overview", js)
            self.assertIn("toggleAgentEnabled", js)
            self.assertIn('"enable"', js)
            self.assertIn('"disable"', js)
            self.assertNotIn("innerHTML", js)
            self.assertNotIn("eval(", js)

    def test_agent_enable_disable_auth_csrf_validation_and_conflicts(self):
        client = self._build_client()

        # Unauthenticated -> 401
        self.assertEqual(client.post("/api/agents/analyst-1/disable").status_code, 401)
        self.assertEqual(client.post("/api/agents/analyst-1/enable").status_code, 401)

        csrf = self._login(client)

        # Missing CSRF -> 403
        self.assertEqual(client.post("/api/agents/analyst-1/disable").status_code, 403)
        self.assertEqual(client.post("/api/agents/analyst-1/enable").status_code, 403)

        # Invalid & missing IDs -> 400 / 404
        self.assertEqual(
            client.post("/api/agents/bad id!/disable", headers={CSRF_HEADER_NAME: csrf}).status_code,
            400,
        )
        self.assertEqual(
            client.post("/api/agents/missing-agent/disable", headers={CSRF_HEADER_NAME: csrf}).status_code,
            404,
        )

        # Disable active agent -> 200, reversible, preserves fields
        dis = client.post("/api/agents/analyst-1/disable", headers={CSRF_HEADER_NAME: csrf})
        self.assertEqual(dis.status_code, 200)
        dis_json = dis.get_json()
        self.assertFalse(dis_json["agent"]["enabled"])
        self.assertEqual(dis_json["actor"], "nitin")
        self.assertEqual(dis_json["agent"]["skill_ids"], ["skill-alpha"])
        self.assertEqual(dis_json["agent"]["tool_ids"], ["utc_time"])

        # Duplicate disable -> 409 conflict
        dup_dis = client.post("/api/agents/analyst-1/disable", headers={CSRF_HEADER_NAME: csrf})
        self.assertEqual(dup_dis.status_code, 409)
        self.assertEqual(dup_dis.get_json()["error"], "agent_already_disabled")

        # Re-enable disabled agent -> 200
        en = client.post("/api/agents/analyst-1/enable", headers={CSRF_HEADER_NAME: csrf})
        self.assertEqual(en.status_code, 200)
        self.assertTrue(en.get_json()["agent"]["enabled"])
        self.assertEqual(en.get_json()["actor"], "nitin")

        # Duplicate enable -> 409 conflict
        dup_en = client.post("/api/agents/analyst-1/enable", headers={CSRF_HEADER_NAME: csrf})
        self.assertEqual(dup_en.status_code, 409)
        self.assertEqual(dup_en.get_json()["error"], "agent_already_enabled")

    def test_concurrent_disable_updates_safely(self):
        from concurrent.futures import ThreadPoolExecutor

        def _worker(_idx):
            _, changed = self.registry.disable_agent("analyst-1")
            return changed

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_worker, range(6)))

        self.assertEqual(sum(1 for r in results if r), 1)
        self.assertFalse(self.registry.get_agent("analyst-1").enabled)


if __name__ == "__main__":
    unittest.main()
