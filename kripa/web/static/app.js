"use strict";

(function () {
  var csrfToken = null;
  var currentUser = null;
  var activeRunId = null;

  function generateIdempotencyKey() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return "kripa-" + window.crypto.randomUUID();
    }
    return "kripa-" + String(Date.now()) + "-" + String(Math.random()).slice(2, 10);
  }

  function byId(id) {
    return document.getElementById(id);
  }

  function formatInr(raw) {
    if (raw === null || raw === undefined || raw === "") {
      return "--";
    }
    var num = Number(raw);
    if (!Number.isFinite(num)) {
      return String(raw);
    }
    var sign = num < 0 ? "-" : "";
    return sign + "\u20B9" + Math.abs(num).toLocaleString("en-IN", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });
  }

  function applyPnlClass(el, raw) {
    el.classList.remove("pos", "neg");
    var num = Number(raw);
    if (!Number.isFinite(num) || num === 0) {
      return;
    }
    el.classList.add(num > 0 ? "pos" : "neg");
  }

  function setText(id, text) {
    var el = byId(id);
    if (el) {
      el.textContent = text;
    }
  }

  function showLogin(message) {
    csrfToken = null;
    currentUser = null;
    byId("dashboard-view").classList.add("hidden");
    byId("login-view").classList.remove("hidden");
    var err = byId("login-error");
    if (message) {
      err.textContent = message;
      err.classList.remove("hidden");
    } else {
      err.textContent = "";
      err.classList.add("hidden");
    }
  }

  function showDashboard() {
    byId("login-view").classList.add("hidden");
    byId("dashboard-view").classList.remove("hidden");
    setText("auth-user", "User: " + (currentUser || "--"));
  }

  function showBanner(message, isError) {
    var banner = byId("global-banner");
    if (!message) {
      banner.textContent = "";
      banner.classList.add("hidden");
      banner.classList.remove("banner-error");
      return;
    }
    banner.textContent = message;
    banner.classList.remove("hidden");
    if (isError) {
      banner.classList.add("banner-error");
    } else {
      banner.classList.remove("banner-error");
    }
  }

  function apiGet(path) {
    return fetch(path, {
      method: "GET",
      credentials: "same-origin",
      headers: { Accept: "application/json" },
    }).then(function (resp) {
      if (resp.status === 401) {
        var err401 = new Error("Session expired. Please sign in again.");
        err401.code = 401;
        throw err401;
      }
      return resp.json().catch(function () {
        return {};
      }).then(function (data) {
        if (!resp.ok) {
          var err = new Error(data.error || ("Request failed (" + resp.status + ")"));
          err.code = resp.status;
          throw err;
        }
        return data;
      });
    });
  }

  function renderOverview(data) {
    setText("kpi-initial", formatInr(data.initial_capital));
    setText("kpi-cash", formatInr(data.cash));
    setText("kpi-portfolio", formatInr(data.portfolio_value));
    setText("kpi-equity", formatInr(data.total_equity));

    var realized = byId("kpi-realized");
    realized.textContent = formatInr(data.realized_pnl);
    applyPnlClass(realized, data.realized_pnl);

    var unrealized = byId("kpi-unrealized");
    unrealized.textContent = formatInr(data.unrealized_pnl);
    applyPnlClass(unrealized, data.unrealized_pnl);

    var today = byId("kpi-today");
    today.textContent = formatInr(data.today_pnl);
    applyPnlClass(today, data.today_pnl);
  }

  function renderRisk(data) {
    setText("risk-warning", "\u20B9" + data.warning_loss);
    setText("risk-cutoff", "\u20B9" + data.cutoff_loss);

    var dailyPnl = byId("risk-daily-pnl");
    dailyPnl.textContent = formatInr(data.combined_daily_pnl);
    applyPnlClass(dailyPnl, data.combined_daily_pnl);

    setText("risk-allowance", formatInr(data.remaining_loss_allowance));
    setText("risk-buy-perm", data.allow_new_buys ? "ALLOWED" : "BLOCKED (CUTOFF)");

    var badge = byId("risk-status-badge");
    badge.className = "badge";
    if (data.status === "cutoff") {
      badge.classList.add("badge-danger");
      badge.textContent = "CUTOFF";
    } else if (data.status === "warning") {
      badge.classList.add("badge-warn");
      badge.textContent = "WARNING";
    } else {
      badge.classList.add("badge-ok");
      badge.textContent = "NORMAL";
    }

    var cutoff = Math.max(1, Number(data.cutoff_loss) || 100);
    var combined = Number(data.combined_daily_pnl) || 0;
    var usedLoss = combined < 0 ? Math.min(cutoff, Math.abs(combined)) : 0;
    var pct = Math.round((usedLoss / cutoff) * 100);
    var fill = byId("risk-bar-fill");
    fill.style.width = pct + "%";
    fill.style.background = data.status === "cutoff"
      ? "var(--red)"
      : data.status === "warning"
        ? "var(--amber)"
        : "var(--green)";

    setText("risk-message", data.warning_message || "Within daily loss limits.");
  }

  function renderStatus(data) {
    setText("ist-clock", "IST: " + (data.current_time_ist || "--").slice(0, 19).replace("T", " "));
    setText("session-badge", "NSE: " + String(data.session_state || "--").toUpperCase());
    setText("status-session", String(data.session_state || "--").toUpperCase());
    setText("status-next-open", (data.next_market_open_ist || "--").slice(0, 19).replace("T", " "));

    var md = data.market_data || {};
    setText("status-md-source", md.provider_name || "--");
    setText(
      "status-md-updated",
      md.last_successful_update ? md.last_successful_update.slice(0, 19).replace("T", " ") : "No live fetch yet"
    );

    var sched = data.scheduler || {};
    setText("status-cycles", String(sched.cycle_count != null ? sched.cycle_count : 0));

    var mdBadge = byId("md-health-badge");
    mdBadge.className = "badge";
    if (md.connected) {
      mdBadge.classList.add("badge-ok");
      mdBadge.textContent = "CONNECTED";
    } else {
      mdBadge.classList.add("badge-nse");
      mdBadge.textContent = "OFFLINE / IDLE";
    }
  }

  function renderSvgChart(overviewData) {
    var svg = byId("performance-svg");
    while (svg.firstChild) {
      svg.removeChild(svg.firstChild);
    }
    var ns = "http://www.w3.org/2000/svg";
    var items = [
      { label: "Cash", value: Number(overviewData.cash) || 0, color: "#3b82f6" },
      { label: "Holdings", value: Number(overviewData.holdings_value) || 0, color: "#6366f1" },
      {
        label: "Realized",
        value: Math.abs(Number(overviewData.realized_pnl) || 0),
        raw: Number(overviewData.realized_pnl) || 0,
        color: (Number(overviewData.realized_pnl) || 0) >= 0 ? "#22c55e" : "#ef4444",
      },
      {
        label: "Unrealized",
        value: Math.abs(Number(overviewData.unrealized_pnl) || 0),
        raw: Number(overviewData.unrealized_pnl) || 0,
        color: (Number(overviewData.unrealized_pnl) || 0) >= 0 ? "#22c55e" : "#ef4444",
      },
    ];

    var maxVal = Math.max(1, Math.max.apply(null, items.map(function (i) { return i.value; })));
    var chartTop = 18;
    var chartHeight = 95;
    var barWidth = 64;
    var gap = 28;
    var startX = 28;

    items.forEach(function (item, idx) {
      var x = startX + idx * (barWidth + gap);
      var h = Math.max(3, Math.round((item.value / maxVal) * chartHeight));
      var y = chartTop + (chartHeight - h);

      var rect = document.createElementNS(ns, "rect");
      rect.setAttribute("x", String(x));
      rect.setAttribute("y", String(y));
      rect.setAttribute("width", String(barWidth));
      rect.setAttribute("height", String(h));
      rect.setAttribute("rx", "3");
      rect.setAttribute("fill", item.color);
      svg.appendChild(rect);

      var valLabel = document.createElementNS(ns, "text");
      valLabel.setAttribute("x", String(x + barWidth / 2));
      valLabel.setAttribute("y", String(y - 4));
      valLabel.setAttribute("text-anchor", "middle");
      valLabel.setAttribute("fill", "#8b949e");
      valLabel.setAttribute("font-size", "10");
      valLabel.textContent = formatInr(item.raw !== undefined ? item.raw : item.value);
      svg.appendChild(valLabel);

      var lbl = document.createElementNS(ns, "text");
      lbl.setAttribute("x", String(x + barWidth / 2));
      lbl.setAttribute("y", "134");
      lbl.setAttribute("text-anchor", "middle");
      lbl.setAttribute("fill", "#e6edf3");
      lbl.setAttribute("font-size", "11");
      lbl.textContent = item.label;
      svg.appendChild(lbl);
    });
  }

  function renderPerformance(perfData, overviewData) {
    var d = perfData.daily || {};
    var e = perfData.experiment || {};
    setText("perf-window", (e.start_date || d.trading_day || "--") + " to " + (e.end_date || d.trading_day || "--"));
    setText("perf-day-start", formatInr(d.starting_capital));
    setText("perf-day-end", formatInr(d.ending_capital));
    setText("perf-day-trades", String(d.trades_count || 0) + " (" + String(d.winning_trades || 0) + "W / " + String(d.losing_trades || 0) + "L)");
    setText("perf-net-return", (e.net_return_pct || "0.00") + "%");
    setText("perf-win-rate", (e.win_rate_pct || "0.00") + "%");
    setText("perf-max-dd", (e.max_drawdown_pct || "0.00") + "%");
    renderSvgChart(overviewData);
  }

  function makeCell(text, cls) {
    var td = document.createElement("td");
    if (cls) {
      td.className = cls;
    }
    td.textContent = text;
    return td;
  }

  function renderPositions(data) {
    var tbody = byId("positions-tbody");
    while (tbody.firstChild) {
      tbody.removeChild(tbody.firstChild);
    }
    var list = data.positions || [];
    setText("positions-count", String(list.length) + " open");
    if (!list.length) {
      var emptyRow = document.createElement("tr");
      var emptyCell = makeCell("No open positions.", "empty-cell");
      emptyCell.colSpan = 7;
      emptyRow.appendChild(emptyCell);
      tbody.appendChild(emptyRow);
      return;
    }

    list.forEach(function (pos) {
      var tr = document.createElement("tr");
      tr.appendChild(makeCell(pos.symbol));
      tr.appendChild(makeCell(String(pos.quantity), "num"));
      tr.appendChild(makeCell(formatInr(pos.average_price), "num"));
      tr.appendChild(makeCell(formatInr(pos.current_price), "num"));
      tr.appendChild(makeCell(formatInr(pos.position_value), "num"));

      var pnlCell = makeCell(formatInr(pos.unrealized_pnl), "num");
      applyPnlClass(pnlCell, pos.unrealized_pnl);
      tr.appendChild(pnlCell);

      tr.appendChild(makeCell(pos.stop_loss ? formatInr(pos.stop_loss) : "--", "num"));
      tbody.appendChild(tr);
    });
  }

  function renderTrades(data) {
    var tbody = byId("trades-tbody");
    while (tbody.firstChild) {
      tbody.removeChild(tbody.firstChild);
    }
    var list = (data.trades || []).slice().reverse();
    setText("trades-count", String(list.length) + " trade(s)");
    if (!list.length) {
      var emptyRow = document.createElement("tr");
      var emptyCell = makeCell("No simulated trades recorded yet.", "empty-cell");
      emptyCell.colSpan = 7;
      emptyRow.appendChild(emptyCell);
      tbody.appendChild(emptyRow);
      return;
    }

    list.forEach(function (t) {
      var tr = document.createElement("tr");
      var sideCell = makeCell(t.side, t.side === "BUY" ? "pos" : "neg");
      tr.appendChild(sideCell);
      tr.appendChild(makeCell(t.symbol));
      tr.appendChild(makeCell(String(t.quantity), "num"));
      tr.appendChild(makeCell(formatInr(t.price), "num"));
      tr.appendChild(makeCell(formatInr(t.charges), "num"));

      var pnlCell = makeCell(t.side === "SELL" ? formatInr(t.realized_pnl) : "--", "num");
      if (t.side === "SELL") {
        applyPnlClass(pnlCell, t.realized_pnl);
      }
      tr.appendChild(pnlCell);

      tr.appendChild(makeCell(String(t.timestamp || "").slice(0, 19).replace("T", " ")));
      tbody.appendChild(tr);
    });
  }

  function clearNode(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function renderEmptyRow(tbodyId, colSpan, message) {
    var tbody = byId(tbodyId);
    clearNode(tbody);
    var tr = document.createElement("tr");
    var td = makeCell(message, "empty-cell");
    td.colSpan = colSpan;
    tr.appendChild(td);
    tbody.appendChild(tr);
  }

  function renderAgentsOverview(data) {
    setText("ag-total", String(data.total_agents || 0));
    setText("ag-active", String(data.enabled_agents || 0));
    setText("ag-skills", String(data.total_skills || 0));
    setText("ag-tools", String(data.total_tools || 0));
    setText("ag-runs", String(data.total_runs || 0));
    setText("ag-approvals", String(data.pending_approvals || 0));
  }

  function renderAgentDetail(agent) {
    setText("agent-detail-id", agent.agent_id);
    var body = byId("agent-detail-body");
    clearNode(body);

    var rows = [
      ["Name", agent.name],
      ["Status", agent.enabled ? "ACTIVE" : "RETIRED"],
      ["Description", agent.description || "--"],
      ["Model Preferences", (agent.model_preferences || []).join(", ") || "Configured default"],
      ["Delegation Depth", String(agent.max_delegation_depth || 0)],
      ["Assigned Skills", (agent.skill_ids || []).join(", ") || "None"],
      ["Granted Tools", (agent.tool_ids || []).join(", ") || "None"],
    ];

    rows.forEach(function (pair) {
      var row = document.createElement("div");
      row.className = "kv-row";
      var lbl = document.createElement("span");
      lbl.textContent = pair[0];
      var val = document.createElement("strong");
      val.textContent = pair[1];
      row.appendChild(lbl);
      row.appendChild(val);
      body.appendChild(row);
    });

    var actionRow = document.createElement("div");
    actionRow.className = "kv-row";
    var actionLabel = document.createElement("span");
    actionLabel.textContent = "Lifecycle Control";
    var actionBtn = document.createElement("button");
    actionBtn.type = "button";
    actionBtn.id = "agent-toggle-btn";
    actionBtn.className = agent.enabled ? "btn btn-danger" : "btn btn-primary";
    actionBtn.textContent = agent.enabled ? "Disable Agent" : "Enable Agent";
    actionBtn.addEventListener("click", function () {
      toggleAgentEnabled(agent.agent_id, !agent.enabled, actionBtn);
    });
    actionRow.appendChild(actionLabel);
    actionRow.appendChild(actionBtn);
    body.appendChild(actionRow);
  }

  function toggleAgentEnabled(agentId, targetEnabled, btn) {
    var action = targetEnabled ? "enable" : "disable";
    btn.disabled = true;
    showBanner(null, false);
    fetch("/api/agents/" + encodeURIComponent(agentId) + "/" + action, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "X-CSRF-Token": csrfToken || "",
        "Accept": "application/json",
      },
    }).then(function (resp) {
      if (resp.status === 401) {
        var err401 = new Error("Session expired. Please sign in again.");
        err401.code = 401;
        throw err401;
      }
      return resp.json().catch(function () {
        return {};
      }).then(function (data) {
        if (!resp.ok) {
          throw new Error(data.error || ("Request failed (" + resp.status + ")"));
        }
        return data;
      });
    }).then(function () {
      return Promise.all([refreshDashboard(), loadAgentDetail(agentId)]);
    }).catch(function (err) {
      btn.disabled = false;
      if (err && err.code === 401) {
        showLogin(err.message);
        return;
      }
      showBanner("Agent update failed: " + (err ? err.message : "Unknown error"), true);
    });
  }

  function loadAgentDetail(agentId) {
    setText("agent-detail-id", "Loading...");
    apiGet("/api/agents/" + encodeURIComponent(agentId)).then(function (data) {
      if (data && data.agent) {
        renderAgentDetail(data.agent);
      }
    }).catch(function (err) {
      if (err && err.code === 401) {
        showLogin(err.message);
        return;
      }
      setText("agent-detail-id", "Error");
    });
  }

  function populateRunAgentSelect(agents) {
    var sel = byId("run-agent-select");
    if (!sel) {
      return;
    }
    var prev = sel.value;
    clearNode(sel);
    var enabledAgents = (agents || []).filter(function (a) { return a.enabled; });
    if (!enabledAgents.length) {
      var opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No enabled agents available";
      sel.appendChild(opt);
      sel.disabled = true;
      return;
    }
    sel.disabled = false;
    enabledAgents.forEach(function (a) {
      var opt = document.createElement("option");
      opt.value = a.agent_id;
      opt.textContent = a.agent_id + " (" + a.name + ")";
      sel.appendChild(opt);
    });
    if (prev && enabledAgents.some(function (a) { return a.agent_id === prev; })) {
      sel.value = prev;
    }
  }

  function renderRunStatusBox(data) {
    var box = byId("run-status-box");
    var pollBtn = byId("run-poll-btn");
    var cancelBtn = byId("run-cancel-btn");
    if (!box || !data || !data.run) {
      return;
    }
    var run = data.run;
    activeRunId = run.run_id;
    box.classList.remove("hidden");
    pollBtn.classList.remove("hidden");
    if (run.status === "pending") {
      cancelBtn.classList.remove("hidden");
    } else {
      cancelBtn.classList.add("hidden");
    }

    clearNode(box);
    var rows = [
      ["Run ID", run.run_id],
      ["Agent", run.agent_id],
      ["Status", run.status],
      ["Approval ID", data.approval_id || run.pending_approval_id || "--"],
      ["Result / Summary", data.response || run.error_summary || run.result_summary || "--"],
    ];
    rows.forEach(function (pair) {
      var row = document.createElement("div");
      row.className = "kv-row";
      var lbl = document.createElement("span");
      lbl.textContent = pair[0];
      var val = document.createElement("strong");
      val.textContent = pair[1];
      row.appendChild(lbl);
      row.appendChild(val);
      box.appendChild(row);
    });
  }

  function pollRunStatus(runId) {
    if (!runId) {
      return;
    }
    apiGet("/api/agents/runs/" + encodeURIComponent(runId)).then(function (data) {
      renderRunStatusBox(data);
    }).catch(function (err) {
      if (err && err.code === 401) {
        showLogin(err.message);
        return;
      }
      showBanner("Failed to fetch run status: " + (err ? err.message : "Unknown error"), true);
    });
  }

  function renderAgentsList(data) {
    var list = data.agents || [];
    populateRunAgentSelect(list);
    setText("agents-count", String(list.length) + " total");
    if (!list.length) {
      renderEmptyRow("agents-tbody", 5, "No agents registered.");
      return;
    }
    var tbody = byId("agents-tbody");
    clearNode(tbody);
    list.forEach(function (a) {
      var tr = document.createElement("tr");
      tr.className = "row-clickable";
      tr.appendChild(makeCell(a.agent_id));
      tr.appendChild(makeCell(a.name));
      tr.appendChild(makeCell(a.enabled ? "ACTIVE" : "RETIRED", a.enabled ? "pos" : "neg"));
      tr.appendChild(makeCell(String((a.skill_ids || []).length), "num"));
      tr.appendChild(makeCell(String((a.tool_ids || []).length), "num"));
      tr.addEventListener("click", function () {
        loadAgentDetail(a.agent_id);
      });
      tbody.appendChild(tr);
    });
  }

  function renderSkills(data) {
    var list = data.skills || [];
    setText("skills-count", String(list.length) + " total");
    if (!list.length) {
      renderEmptyRow("skills-tbody", 5, "No skills registered.");
      return;
    }
    var tbody = byId("skills-tbody");
    clearNode(tbody);
    list.forEach(function (s) {
      var tr = document.createElement("tr");
      tr.appendChild(makeCell(s.skill_id));
      tr.appendChild(makeCell(s.version));
      tr.appendChild(makeCell(s.enabled ? "ENABLED" : "DISABLED", s.enabled ? "pos" : "neg"));
      tr.appendChild(makeCell(s.approved ? "YES" : "NO"));
      tr.appendChild(makeCell((s.assigned_agent_ids || []).join(", ") || "None"));
      tbody.appendChild(tr);
    });
  }

  function renderTools(data) {
    var list = data.tools || [];
    setText("tools-count", String(list.length) + " total");
    if (!list.length) {
      renderEmptyRow("tools-tbody", 5, "No tools registered.");
      return;
    }
    var tbody = byId("tools-tbody");
    clearNode(tbody);
    list.forEach(function (t) {
      var tr = document.createElement("tr");
      tr.appendChild(makeCell(t.tool_id));
      tr.appendChild(makeCell(String(t.risk_level || "").toUpperCase()));
      tr.appendChild(makeCell(t.requires_approval ? "YES" : "NO"));
      tr.appendChild(makeCell(t.enabled ? "ENABLED" : "DISABLED", t.enabled ? "pos" : "neg"));
      tr.appendChild(makeCell((t.granted_agent_ids || []).join(", ") || "None"));
      tbody.appendChild(tr);
    });
  }

  function renderRuns(data) {
    var list = (data.runs || []).slice().reverse();
    setText("runs-count", String(list.length) + " run(s)");
    if (!list.length) {
      renderEmptyRow("runs-tbody", 6, "No agent runs recorded.");
      return;
    }
    var tbody = byId("runs-tbody");
    clearNode(tbody);
    list.forEach(function (r) {
      var tr = document.createElement("tr");
      tr.appendChild(makeCell(r.run_id));
      tr.appendChild(makeCell(r.agent_id));
      tr.appendChild(makeCell(r.status));
      tr.appendChild(makeCell(r.error_summary || r.result_summary || "--"));
      tr.appendChild(makeCell(r.executed_tool_id || r.pending_tool_id || "--"));
      tr.appendChild(makeCell(String(r.started_at || r.created_at || "--").slice(0, 19).replace("T", " ")));
      tbody.appendChild(tr);
    });
  }

  function renderApprovals(data) {
    var list = (data.approvals || []).slice().reverse();
    setText("approvals-count", String(list.length) + " record(s)");
    if (!list.length) {
      renderEmptyRow("approvals-tbody", 6, "No approval requests recorded.");
      return;
    }
    var tbody = byId("approvals-tbody");
    clearNode(tbody);
    list.forEach(function (ap) {
      var tr = document.createElement("tr");
      tr.appendChild(makeCell(ap.approval_id));
      tr.appendChild(makeCell(ap.status));
      tr.appendChild(makeCell(ap.agent_id || "--"));
      tr.appendChild(makeCell(ap.tool_id || "--"));
      tr.appendChild(makeCell(ap.action || "--"));
      tr.appendChild(makeCell(String(ap.expires_at || "--").slice(0, 19).replace("T", " ")));
      tbody.appendChild(tr);
    });
  }

  function refreshDashboard() {
    setText("last-updated", "Refreshing...");
    showBanner(null, false);
    return Promise.all([
      apiGet("/api/paper/overview"),
      apiGet("/api/paper/risk"),
      apiGet("/api/paper/positions"),
      apiGet("/api/paper/trades"),
      apiGet("/api/paper/performance"),
      apiGet("/api/paper/status"),
      apiGet("/api/agents/overview"),
      apiGet("/api/agents"),
      apiGet("/api/agents/skills"),
      apiGet("/api/agents/tools"),
      apiGet("/api/agents/runs"),
      apiGet("/api/agents/approvals"),
    ]).then(function (results) {
      renderOverview(results[0]);
      renderRisk(results[1]);
      renderPositions(results[2]);
      renderTrades(results[3]);
      renderPerformance(results[4], results[0]);
      renderStatus(results[5]);
      renderAgentsOverview(results[6]);
      renderAgentsList(results[7]);
      renderSkills(results[8]);
      renderTools(results[9]);
      renderRuns(results[10]);
      renderApprovals(results[11]);
      setText("last-updated", "Updated " + new Date().toLocaleTimeString());
    }).catch(function (err) {
      if (err && err.code === 401) {
        showLogin(err.message);
        return;
      }
      setText("last-updated", "Update failed");
      showBanner("Failed to refresh dashboard: " + (err ? err.message : "Unknown error"), true);
    });
  }

  function bootstrap() {
    apiGet("/api/auth/me").then(function (me) {
      currentUser = me.username;
      csrfToken = me.csrf_token;
      showDashboard();
      return refreshDashboard();
    }).catch(function () {
      showLogin(null);
    });

    byId("login-form").addEventListener("submit", function (evt) {
      evt.preventDefault();
      var username = byId("username").value.trim();
      var password = byId("password").value;
      byId("login-error").classList.add("hidden");

      fetch("/api/auth/login", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: username, password: password }),
      }).then(function (resp) {
        return resp.json().catch(function () {
          return {};
        }).then(function (data) {
          if (!resp.ok) {
            throw new Error(
              resp.status === 429
                ? "Too many failed attempts. Please wait and try again."
                : "Invalid username or password."
            );
          }
          return data;
        });
      }).then(function (data) {
        byId("password").value = "";
        currentUser = data.username;
        csrfToken = data.csrf_token;
        showDashboard();
        return refreshDashboard();
      }).catch(function (err) {
        showLogin(err.message || "Authentication failed.");
      });
    });

    byId("refresh-btn").addEventListener("click", function () {
      refreshDashboard();
    });

    byId("logout-btn").addEventListener("click", function () {
      fetch("/api/auth/logout", {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-CSRF-Token": csrfToken || "" },
      }).finally(function () {
        showLogin(null);
      });
    });

    var runForm = byId("agent-run-form");
    if (runForm) {
      runForm.addEventListener("submit", function (evt) {
        evt.preventDefault();
        var agentId = byId("run-agent-select").value;
        var task = byId("run-task-input").value;
        var submitBtn = byId("run-submit-btn");
        if (!agentId || !task.trim()) {
          return;
        }
        submitBtn.disabled = true;
        showBanner(null, false);
        var idemKey = generateIdempotencyKey();
        fetch("/api/agents/" + encodeURIComponent(agentId) + "/runs", {
          method: "POST",
          credentials: "same-origin",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": csrfToken || "",
            "Idempotency-Key": idemKey,
          },
          body: JSON.stringify({ task: task }),
        }).then(function (resp) {
          if (resp.status === 401) {
            var err401 = new Error("Session expired. Please sign in again.");
            err401.code = 401;
            throw err401;
          }
          return resp.json().catch(function () { return {}; }).then(function (data) {
            if (!resp.ok) {
              throw new Error(data.error || ("Run failed (" + resp.status + ")"));
            }
            return data;
          });
        }).then(function (data) {
          byId("run-task-input").value = "";
          renderRunStatusBox(data);
          return refreshDashboard();
        }).catch(function (err) {
          if (err && err.code === 401) {
            showLogin(err.message);
            return;
          }
          showBanner("Agent run failed: " + (err ? err.message : "Unknown error"), true);
        }).finally(function () {
          submitBtn.disabled = false;
        });
      });
    }

    var pollBtn = byId("run-poll-btn");
    if (pollBtn) {
      pollBtn.addEventListener("click", function () {
        pollRunStatus(activeRunId);
      });
    }

    var cancelBtn = byId("run-cancel-btn");
    if (cancelBtn) {
      cancelBtn.addEventListener("click", function () {
        if (!activeRunId) {
          return;
        }
        cancelBtn.disabled = true;
        fetch("/api/agents/runs/" + encodeURIComponent(activeRunId) + "/cancel", {
          method: "POST",
          credentials: "same-origin",
          headers: { "X-CSRF-Token": csrfToken || "" },
        }).then(function (resp) {
          if (resp.status === 401) {
            var err401 = new Error("Session expired. Please sign in again.");
            err401.code = 401;
            throw err401;
          }
          return resp.json().catch(function () { return {}; }).then(function (data) {
            if (!resp.ok) {
              throw new Error(data.error || ("Cancel failed (" + resp.status + ")"));
            }
            return data;
          });
        }).then(function (data) {
          renderRunStatusBox(data);
          return refreshDashboard();
        }).catch(function (err) {
          if (err && err.code === 401) {
            showLogin(err.message);
            return;
          }
          showBanner("Cancel failed: " + (err ? err.message : "Unknown error"), true);
        }).finally(function () {
          cancelBtn.disabled = false;
        });
      });
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
