"""Authenticated, strictly read-only Agent Manager API endpoints (Stage D2C)."""

from flask import Blueprint, current_app, g, jsonify, request

from kripa.agent_manager.contracts import validate_id
from kripa.agent_manager.registry import AgentNotFoundError, AgentRegistry
from kripa.agent_manager.runtime import AgentManagerRuntimeRepository, AgentRuntime
from kripa.agent_manager.skills.manager import SkillManager
from kripa.agent_manager.store import AgentManagerStore
from kripa.agent_manager.tools.executor import build_default_tool_executor
from kripa.agent_manager.tools.registry import ToolRegistry
from kripa.agent_manager.tools.repositories import (
    AgentManagerApprovalRepository,
    AgentManagerToolRepository,
)
from kripa.web.agent_ops import (
    IdempotencyCapacityError,
    IdempotencyConflictError,
    IdempotencyKeyError,
    PendingRequestCapacityError,
    PendingToolRequestStore,
    RunIdempotencyStore,
    hash_value,
    validate_idempotency_key,
)


agents_bp = Blueprint("agents_readonly", __name__, url_prefix="/api/agents")


def _get_agent_components():
    ext = current_app.extensions
    store = ext.get("kripa_agent_store") or AgentManagerStore()
    registry = ext.get("kripa_agent_registry") or AgentRegistry(store=store)
    skills = ext.get("kripa_skill_manager") or SkillManager(store=store)
    tool_repo = AgentManagerToolRepository(store=store)
    tool_registry = ext.get("kripa_tool_registry") or ToolRegistry(repository=tool_repo)
    approval_repo = ext.get("kripa_approval_repository") or AgentManagerApprovalRepository(store=store)
    return store, registry, skills, tool_registry, approval_repo


def _get_runtime_components():
    ext = current_app.extensions
    store = ext.get("kripa_agent_store") or AgentManagerStore()
    runtime = ext.get("kripa_agent_runtime")
    if runtime is None:
        runtime = AgentRuntime(
            repository=AgentManagerRuntimeRepository(store=store),
            tool_executor=build_default_tool_executor(store=store),
        )
    pending = ext.get("kripa_pending_requests") or PendingToolRequestStore()
    idempotency = ext.get("kripa_idempotency_store") or RunIdempotencyStore()
    return runtime, pending, idempotency


def _safe_agent_summary(agent):
    return {
        "agent_id": agent.agent_id,
        "name": agent.name,
        "description": agent.description,
        "enabled": agent.enabled,
        "model_preferences": list(agent.model_preferences),
        "skill_ids": list(agent.skill_ids),
        "tool_ids": list(agent.tool_ids),
        "parent_agent_id": agent.parent_agent_id,
        "max_delegation_depth": agent.max_delegation_depth,
    }


def _safe_skill_summary(skill, assigned_agents):
    return {
        "skill_id": skill.skill_id,
        "name": skill.name,
        "description": skill.description,
        "version": skill.version,
        "source": skill.source,
        "enabled": skill.enabled,
        "approved": bool(skill.metadata.get("human_digest_confirmation") is True),
        "assigned_agent_ids": list(assigned_agents),
    }


def _safe_tool_summary(tool, granted_agents):
    return {
        "tool_id": tool.tool_id,
        "name": tool.name,
        "description": tool.description,
        "risk_level": tool.risk_level,
        "requires_approval": tool.requires_approval,
        "enabled": tool.enabled,
        "granted_agent_ids": list(granted_agents),
    }


def _safe_run_summary(run):
    meta = run.metadata or {}
    return {
        "run_id": run.run_id,
        "agent_id": run.agent_id,
        "status": run.status,
        "created_at": run.created_at,
        "started_at": run.started_at,
        "completed_at": run.completed_at,
        "result_summary": run.result_summary,
        "error_summary": run.error_summary,
        "executed_tool_id": meta.get("executed_tool_id"),
        "pending_tool_id": meta.get("pending_tool_id"),
        "pending_approval_id": meta.get("pending_approval_id"),
    }


def _safe_approval_summary(approval):
    return {
        "approval_id": approval.approval_id,
        "run_id": approval.run_id,
        "agent_id": approval.agent_id,
        "tool_id": approval.tool_id,
        "action": approval.action,
        "status": approval.status,
        "requested_at": approval.requested_at,
        "expires_at": approval.expires_at,
        "decided_at": approval.decided_at,
        "rationale": approval.rationale,
    }


@agents_bp.route("/overview", methods=["GET"])
def overview():
    store, registry, skills_mgr, tool_registry, approval_repo = _get_agent_components()
    agents = registry.list_agents(include_retired=True)
    skills = skills_mgr.list_skills(include_disabled=True)
    tools = tool_registry.list_tools(include_disabled=True)
    snapshot = store.load()
    approvals = approval_repo.list_approvals()

    return (
        jsonify(
            {
                "total_agents": len(agents),
                "enabled_agents": sum(1 for a in agents if a.enabled),
                "disabled_agents": sum(1 for a in agents if not a.enabled),
                "total_skills": len(skills),
                "enabled_skills": sum(1 for s in skills if s.enabled),
                "total_tools": len(tools),
                "enabled_tools": sum(1 for t in tools if t.enabled),
                "total_runs": len(snapshot.runs),
                "waiting_approval_runs": sum(
                    1 for r in snapshot.runs if r.status == "waiting_approval"
                ),
                "pending_approvals": sum(1 for ap in approvals if ap.status == "pending"),
                "read_only": True,
            }
        ),
        200,
    )


@agents_bp.route("", methods=["GET"])
def list_agents():
    _store, registry, _skills, _tools, _approvals = _get_agent_components()
    agents = registry.list_agents(include_retired=True)
    return (
        jsonify(
            {
                "agents": [_safe_agent_summary(a) for a in agents],
                "count": len(agents),
            }
        ),
        200,
    )


@agents_bp.route("/skills", methods=["GET"])
def list_skills():
    _store, registry, skills_mgr, _tools, _approvals = _get_agent_components()
    agents = registry.list_agents(include_retired=True)
    skills = skills_mgr.list_skills(include_disabled=True)
    assignments = {}
    for agent in agents:
        for sid in agent.skill_ids:
            assignments.setdefault(sid, []).append(agent.agent_id)

    return (
        jsonify(
            {
                "skills": [
                    _safe_skill_summary(s, sorted(assignments.get(s.skill_id, ())))
                    for s in skills
                ],
                "count": len(skills),
            }
        ),
        200,
    )


@agents_bp.route("/tools", methods=["GET"])
def list_tools():
    _store, registry, _skills, tool_registry, _approvals = _get_agent_components()
    agents = registry.list_agents(include_retired=True)
    tools = tool_registry.list_tools(include_disabled=True)
    grants = {}
    for agent in agents:
        for tid in agent.tool_ids:
            grants.setdefault(tid, []).append(agent.agent_id)

    return (
        jsonify(
            {
                "tools": [
                    _safe_tool_summary(t, sorted(grants.get(t.tool_id, ())))
                    for t in tools
                ],
                "count": len(tools),
            }
        ),
        200,
    )


@agents_bp.route("/runs", methods=["GET"])
def list_runs():
    store, _registry, _skills, _tools, _approvals = _get_agent_components()
    agent_id_param = request.args.get("agent_id")
    limit_param = request.args.get("limit")

    if agent_id_param is not None and agent_id_param.strip():
        try:
            validate_id(agent_id_param.strip(), "agent_id")
        except ValueError:
            return jsonify({"error": "invalid_agent_id"}), 400
        agent_filter = agent_id_param.strip()
    else:
        agent_filter = None

    limit = None
    if limit_param is not None and limit_param.strip():
        try:
            limit = int(limit_param)
            if limit < 1 or limit > 200:
                return jsonify({"error": "invalid_limit"}), 400
        except ValueError:
            return jsonify({"error": "invalid_limit"}), 400

    snapshot = store.load()
    runs = list(snapshot.runs)
    if agent_filter is not None:
        runs = [r for r in runs if r.agent_id == agent_filter]
    if limit is not None:
        runs = runs[-limit:]

    return (
        jsonify(
            {
                "runs": [_safe_run_summary(r) for r in runs],
                "count": len(runs),
            }
        ),
        200,
    )


@agents_bp.route("/runs/<run_id>", methods=["GET"])
def get_run(run_id):
    try:
        validate_id(run_id, "run_id")
    except ValueError:
        return jsonify({"error": "invalid_run_id"}), 400

    store, _registry, _skills, _tools, _approvals = _get_agent_components()
    snapshot = store.load()
    for run in snapshot.runs:
        if run.run_id == run_id:
            return jsonify({"run": _safe_run_summary(run)}), 200
    return jsonify({"error": "run_not_found"}), 404


@agents_bp.route("/approvals", methods=["GET"])
def list_approvals():
    _store, _registry, _skills, _tools, approval_repo = _get_agent_components()
    approvals = approval_repo.list_approvals()
    return (
        jsonify(
            {
                "approvals": [_safe_approval_summary(ap) for ap in approvals],
                "count": len(approvals),
            }
        ),
        200,
    )


@agents_bp.route("/<agent_id>", methods=["GET"])
def get_agent(agent_id):
    try:
        validate_id(agent_id, "agent_id")
    except ValueError:
        return jsonify({"error": "invalid_agent_id"}), 400

    _store, registry, skills_mgr, tool_registry, _approvals = _get_agent_components()
    try:
        agent = registry.get_agent(agent_id)
    except AgentNotFoundError:
        return jsonify({"error": "agent_not_found"}), 404

    skills_by_id = {s.skill_id: s for s in skills_mgr.list_skills(include_disabled=True)}
    tools_by_id = {t.tool_id: t for t in tool_registry.list_tools(include_disabled=True)}

    assigned_skills = []
    for sid in agent.skill_ids:
        skill = skills_by_id.get(sid)
        if skill is not None:
            assigned_skills.append(_safe_skill_summary(skill, [agent.agent_id]))
        else:
            assigned_skills.append({"skill_id": sid, "missing": True})

    granted_tools = []
    for tid in agent.tool_ids:
        tool = tools_by_id.get(tid)
        if tool is not None:
            granted_tools.append(_safe_tool_summary(tool, [agent.agent_id]))
        else:
            granted_tools.append({"tool_id": tid, "missing": True})

    detail = _safe_agent_summary(agent)
    detail["assigned_skills"] = assigned_skills
    detail["granted_tools"] = granted_tools
    return jsonify({"agent": detail}), 200


@agents_bp.route("/<agent_id>/enable", methods=["POST"])
def enable_agent(agent_id):
    return _toggle_agent_enabled(agent_id, True)


@agents_bp.route("/<agent_id>/disable", methods=["POST"])
def disable_agent(agent_id):
    return _toggle_agent_enabled(agent_id, False)


def _toggle_agent_enabled(agent_id, target_enabled: bool):
    try:
        validate_id(agent_id, "agent_id")
    except ValueError:
        return jsonify({"error": "invalid_agent_id"}), 400

    _store, registry, _skills, _tools, _approvals = _get_agent_components()
    try:
        updated, changed = (
            registry.enable_agent(agent_id)
            if target_enabled
            else registry.disable_agent(agent_id)
        )
    except AgentNotFoundError:
        return jsonify({"error": "agent_not_found"}), 404
    except (ValueError, TimeoutError, OSError):
        return jsonify({"error": "agent_update_failed"}), 409

    if not changed:
        err = "agent_already_enabled" if target_enabled else "agent_already_disabled"
        return jsonify({"error": err}), 409

    actor = g.kripa_session.username if getattr(g, "kripa_session", None) else None
    return (
        jsonify(
            {
                "agent": _safe_agent_summary(updated),
                "actor": actor,
            }
        ),
        200,
    )


@agents_bp.route("/<agent_id>/runs", methods=["POST"])
def create_and_execute_run(agent_id):
    try:
        validate_id(agent_id, "agent_id")
    except ValueError:
        return jsonify({"error": "invalid_agent_id"}), 400

    try:
        idem_key = validate_idempotency_key(request.headers.get("Idempotency-Key"))
    except IdempotencyKeyError:
        return jsonify({"error": "invalid_idempotency_key"}), 400

    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("task"), str) or not body["task"].strip():
        return jsonify({"error": "invalid_task"}), 400
    task = body["task"]

    _store, registry, _skills, _tools, _approvals = _get_agent_components()
    try:
        agent = registry.get_agent(agent_id)
    except AgentNotFoundError:
        return jsonify({"error": "agent_not_found"}), 404
    if not agent.enabled:
        return jsonify({"error": "agent_disabled"}), 409

    runtime, pending_requests, idempotency_store = _get_runtime_components()
    actor = g.kripa_session.username
    t_digest = hash_value(task)

    try:
        is_owner, entry = idempotency_store.begin(actor, idem_key, agent_id, t_digest)
    except IdempotencyConflictError:
        return jsonify({"error": "idempotency_key_conflict"}), 409
    except IdempotencyCapacityError:
        return jsonify({"error": "idempotency_capacity_exceeded"}), 503

    if not is_owner:
        if entry.done.wait(timeout=30.0) and entry.payload is not None:
            replay_payload = dict(entry.payload)
            replay_payload["idempotent_replay"] = True
            return jsonify(replay_payload), 200
        return jsonify({"error": "run_execution_failed"}), 409

    try:
        result = runtime.run(agent_id, task)
    except ValueError as exc:
        idempotency_store.abort(actor, idem_key, exc)
        return jsonify({"error": "invalid_task"}), 400
    except Exception as exc:
        idempotency_store.abort(actor, idem_key, exc)
        return jsonify({"error": "run_execution_failed"}), 500

    if (
        result.run.status == "waiting_approval"
        and result.approval_id
        and result.pending_tool_request is not None
    ):
        try:
            pending_requests.put(result.run.run_id, result.approval_id, result.pending_tool_request)
        except PendingRequestCapacityError as exc:
            idempotency_store.abort(actor, idem_key, exc)
            return jsonify({"error": "pending_request_capacity_exceeded"}), 503

    payload = {
        "run": _safe_run_summary(result.run),
        "response": result.response,
        "approval_id": result.approval_id,
        "waiting_approval": result.run.status == "waiting_approval",
        "idempotent_replay": False,
    }
    idempotency_store.complete(actor, idem_key, payload)
    return jsonify(payload), 201


@agents_bp.route("/runs/<run_id>/cancel", methods=["POST"])
def cancel_run(run_id):
    try:
        validate_id(run_id, "run_id")
    except ValueError:
        return jsonify({"error": "invalid_run_id"}), 400

    runtime, _pending, _idem = _get_runtime_components()
    try:
        cancelled = runtime.cancel_run(run_id)
    except LookupError:
        return jsonify({"error": "run_not_found"}), 404
    except ValueError:
        return jsonify({"error": "run_cannot_be_cancelled"}), 409
    except (OSError, TimeoutError):
        return jsonify({"error": "run_cancel_failed"}), 500

    return jsonify({"run": _safe_run_summary(cancelled)}), 200
