"use strict";
const $ = (id) => document.getElementById(id);
const canvas = $("navigation"), ctx = canvas.getContext("2d");
let layouts = {}, scene = "demo", floor = null, start = null, goal = null, route = null;
let goal2 = null;   // real: the second goal, reached after `goal` (终点 1 → 终点 2)
const samePlace = (a, b) => !!(a && b && a.floor === b.floor && Math.hypot(a.position[0] - b.position[0], a.position[1] - b.position[1]) < 1e-6);
let live = null, replay = null, timer = null, view = null;
// real-robot mode (go2_multifloor_service.py behind /api/go2real/)
let mode = "sim", realLayout = null, real = null, realTimer = null, realRouteVersion = -1, realFloorSeen = null, realError = "";

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

const building = () => (mode === "real" ? realLayout : layouts[scene]);
const policyInfo = () => (building().policies || {})[$("policy").value] || {};
const defaultRoute = () => policyInfo().default || (building().meta.start ? { start: building().meta.start, goal: building().meta.goal } : null);
const floorInfo = (id) => building().floors.find((f) => f.id === id);
const fmt = (place) => place ? `${place.floor} (${place.position[0].toFixed(2)}, ${place.position[1].toFixed(2)})` : "未设置";
const deg = (rad) => (rad * 180 / Math.PI);

function extent(f) {
  // the walkable area plus a margin, not the whole grid: imported scans have stray points far outside the building
  if (!f._extent) {
    let i0 = Infinity, j0 = Infinity, i1 = -Infinity, j1 = -Infinity;
    for (const [i, j] of f.cells) { i0 = Math.min(i0, i); j0 = Math.min(j0, j); i1 = Math.max(i1, i); j1 = Math.max(j1, j); }
    const m = Math.round(1.0 / f.resolution);
    f._extent = f.cells.length ? [Math.max(0, i0 - m), Math.max(0, j0 - m), Math.min(f.shape[0] - 1, i1 + m), Math.min(f.shape[1] - 1, j1 + m)] : [0, 0, f.shape[0] - 1, f.shape[1] - 1];
  }
  const [i0, j0, i1, j1] = f._extent;
  return [f.origin[0] + i0 * f.resolution, f.origin[1] + j0 * f.resolution, (i1 - i0 + 1) * f.resolution, (j1 - j0 + 1) * f.resolution];
}
function fit() {
  const f = floorInfo(floor), [x0, y0, w, h] = extent(f), pad = 16;
  const scale = Math.min((canvas.width - 2 * pad) / w, (canvas.height - 2 * pad) / h);
  // the user's zoom/pan on top of the fitted view: pixel = k * fitted pixel + (dx, dy); reset on a new map or floor
  const key = `${mode}|${building().name || scene}|${floor}`;
  if (zoom.key !== key) Object.assign(zoom, { key, k: 1, dx: 0, dy: 0 });
  view = { scale: scale * zoom.k, ox: (canvas.width - w * scale) / 2 * zoom.k + zoom.dx,
           oy: (canvas.height + h * scale) / 2 * zoom.k + zoom.dy, x0, y0 };
}
const zoom = { key: null, k: 1, dx: 0, dy: 0 };
function zoomAt(u, v, factor) {                      // keep the map point under canvas pixel (u, v) in place
  const k = Math.min(40, Math.max(0.5, zoom.k * factor)), f = k / zoom.k;
  zoom.dx = u - (u - zoom.dx) * f; zoom.dy = v - (v - zoom.dy) * f; zoom.k = k; draw();
}
function canvasPoint(event) {
  // canvas pixel under the pointer; the CSS box may letterbox the picture (object-fit: contain with a max-height)
  const r = canvas.getBoundingClientRect(), s = Math.min(r.width / canvas.width, r.height / canvas.height);
  const left = r.left + (r.width - canvas.width * s) / 2, top = r.top + (r.height - canvas.height * s) / 2;
  return [(event.clientX - left) / s, (event.clientY - top) / s];
}
const px = (x, y) => [view.ox + (x - view.x0) * view.scale, view.oy - (y - view.y0) * view.scale];

function line(points, color, width, dash) {
  if (points.length < 2) return;
  ctx.beginPath();
  points.forEach((p, i) => { const [u, v] = px(p[0], p[1]); i ? ctx.lineTo(u, v) : ctx.moveTo(u, v); });
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.lineJoin = "round"; ctx.stroke();
  ctx.setLineDash([]);
}
function label(place, text) {
  const [u, v] = px(place[0], place[1]);
  ctx.font = "bold 13px system-ui"; ctx.lineWidth = 3; ctx.strokeStyle = "#fff"; ctx.strokeText(text, u + 8, v - 8);
  ctx.fillStyle = "#10191c"; ctx.fillText(text, u + 8, v - 8);
}
function dot(place, color, radius) {
  const [u, v] = px(place[0], place[1]);
  ctx.beginPath(); ctx.arc(u, v, radius, 0, 2 * Math.PI); ctx.fillStyle = color; ctx.fill();
  ctx.strokeStyle = "#10191c"; ctx.lineWidth = 2; ctx.stroke();
}
function arrow(place, yaw, color, length) {
  const [u, v] = px(place[0], place[1]);
  ctx.beginPath(); ctx.moveTo(u, v); ctx.lineTo(u + length * Math.cos(yaw), v - length * Math.sin(yaw));
  ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.stroke();
}

function draw() {
  if (!building() || !floor || !floorInfo(floor)) { ctx.clearRect(0, 0, canvas.width, canvas.height); return; }
  fit();
  const f = floorInfo(floor), cell = Math.max(1, f.resolution * view.scale + 0.6);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#cfe3da";
  for (const [i, j] of f.cells) { const [u, v] = px(f.origin[0] + i * f.resolution, f.origin[1] + j * f.resolution); ctx.fillRect(u - cell / 2, v - cell / 2, cell, cell); }
  ctx.fillStyle = "#5d6b70";
  for (const [i, j] of f.walls) { const [u, v] = px(f.origin[0] + i * f.resolution, f.origin[1] + j * f.resolution); ctx.fillRect(u - cell / 2, v - cell / 2, cell, cell); }
  for (const c of building().connectors) {
    if (c.lower !== floor && c.upper !== floor) continue;
    line(c.path, "rgba(197,139,58,.55)", Math.max(4, c.width * view.scale * 0.8));
    const portal = c.lower === floor ? c.path[0] : c.path[c.path.length - 1], [u, v] = px(portal[0], portal[1]);
    ctx.fillStyle = "#4a2f0b"; ctx.font = "bold 12px system-ui";
    ctx.fillText(`${c.id} ${c.lower === floor ? "↑" + c.upper : "↓" + c.lower}`, u - 30, v - 10);
  }
  if (route) for (const s of route.segments) {
    if (s.type === "floor" && s.floor === floor) line(s.path, "#2f7fe0", 3, mode === "real" && !(real && real.running) ? [8, 5] : []);
    if (s.type === "connector" && (s.from_floor === floor || s.to_floor === floor)) line(s.path, "#2f7fe0", 3, [7, 5]);
  }
  if (mode === "real" && real && real.trail) {
    const near = real.trail.filter((p) => p[4] === floor || (p[4] === null && nearestFloors(p[2] - 0.3).includes(floor)));
    line(near, "rgba(255,90,79,.7)", 1.5);
  }
  if (mode === "real" && real && real.local_map && real.local_map.floor === floor && $("show-local").checked) {
    // the rolling local obstacle map: inflated margin first, then the cells something was seen in
    const lm = real.local_map, c = Math.max(1, lm.resolution * view.scale + 0.6);
    ctx.fillStyle = "rgba(231,76,60,.18)";
    for (const [x, y] of lm.margin) { const [u, v] = px(x, y); ctx.fillRect(u - c / 2, v - c / 2, c, c); }
    for (const [x, y, k] of lm.cells) {
      const [u, v] = px(x, y);
      ctx.fillStyle = k === 1 ? "rgba(192,57,43,.85)" : "rgba(142,68,173,.85)";
      ctx.fillRect(u - c / 2, v - c / 2, c, c);
    }
  }
  if (mode === "real" && real && real.detour && real.detour.floor === floor) line(real.detour.path, "#b03cc8", 3.5, [6, 4]);
  if (mode === "real" && real && real.lidar && real.lidar.floor === floor && $("show-lidar").checked) {
    ctx.fillStyle = "#ff9f1c";
    for (const [x, y] of real.lidar.points) { const [u, v] = px(x, y); ctx.fillRect(u - 1.5, v - 1.5, 3, 3); }
  }
  if (start && start.floor === floor) {
    dot(start.position, "#5fd38d", 7);
    if (mode === "real" && $("start-mode").value === "pose") arrow(start.position, Number($("start-yaw").value) * Math.PI / 180, "#5fd38d", 22);
  }
  if (goal && goal.floor === floor) { dot(goal.position, "#ffbf00", 7); if (mode === "real" && goal2) label(goal.position, "1"); }
  if (mode === "real" && goal2 && goal2.floor === floor) { dot(goal2.position, "#ff8a3d", 7); label(goal2.position, "2"); }
  if (mode === "real") {
    if (real && real.pose) {
      const [x, y, z, yaw] = real.pose;
      if (real.floor === floor || (real.floor === null && nearestFloors(z - 0.3).includes(floor))) {
        arrow([x, y], yaw, "#ff5a4f", 20); dot([x, y], "#ff5a4f", 7);
      }
    }
  } else {
    const robot = replay || live;
    if (robot && (robot.floor === floor || (robot.floor === null && robot.near.includes(floor)))) dot(robot.position, "#ff5a4f", 6);
  }
}

function tabs() {
  $("floors").replaceChildren(...building().floors.map((f) => {
    const b = document.createElement("button");
    b.textContent = `${f.name || f.id}（${f.elevation.toFixed(1)} m）`;
    b.className = f.id === floor ? "on" : "";
    b.onclick = () => { floor = f.id; tabs(); draw(); };
    return b;
  }));
}

function places() {
  $("places").textContent = mode === "real" && goal2 ? `起点：${fmt(start)}　终点 1：${fmt(goal)}　终点 2：${fmt(goal2)}`
    : `起点：${fmt(start)}　终点：${fmt(goal)}`;
}

function selectScene(name) {
  scene = name; route = null; live = replay = null;
  const b = building();
  floor = b.floors[0].id;
  const suggested = defaultRoute();
  start = suggested ? suggested.start : null; goal = suggested ? suggested.goal : null;
  const src = b.source ? ` 来源：${b.source.name || b.source.url || ""}（${b.source.license || "许可未注明"}）` : "";
  $("scene-note").textContent = (b.simulated ? "可仿真。" : "只有地图，可预览路线，不能运行仿真。") + (b.meta.note ? ` ${b.meta.note}。` : "") + src;
  $("segments").replaceChildren(); $("nav-status").textContent = "点击地图选择起点和终点，然后预览路线。";
  $("run").disabled = true;
  tabs(); places(); limitNote(); draw();
}

function refusedText() {
  const refused = policyInfo().refused || {};
  return building().connectors.map((c) => (refused[c.id] && refused[c.id].up) ? `${c.id}：${refused[c.id].up}` : null).filter(Boolean).join("；") || "无";
}
function limitNote() {
  const info = policyInfo();
  $("limit-note").textContent = info.max_riser ? `当前策略规划时允许的踏步高：${(info.max_riser * 100).toFixed(0)} cm（Go2 官方标称 16 cm；超过的部分只在仿真里验证过）。被拒的连接：${refusedText()}` : "";
}

function nearestFloors(z) {
  return building().floors.filter((f) => Math.abs(f.elevation - z) < 3.2).map((f) => f.id);
}

// zoom and pan: wheel = zoom at the cursor, drag = pan, two fingers = pinch; a press that did not move is still a click
const pointers = new Map();
let dragged = false, pinch = null;
canvas.addEventListener("wheel", (event) => {
  if (!view) return;
  event.preventDefault();
  const [u, v] = canvasPoint(event);
  zoomAt(u, v, Math.exp(-event.deltaY * (event.deltaMode === 1 ? 0.05 : 0.0015)));
}, { passive: false });
canvas.addEventListener("pointerdown", (event) => {
  pointers.set(event.pointerId, canvasPoint(event));
  if (pointers.size === 1) dragged = false;
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", (event) => {
  const last = pointers.get(event.pointerId);
  if (!last || !view) return;
  const p = canvasPoint(event);
  if (pointers.size === 2) {
    pointers.set(event.pointerId, p);
    const [a, b] = [...pointers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
    const c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    if (pinch) { zoom.dx += c[0] - pinch.c[0]; zoom.dy += c[1] - pinch.c[1]; zoomAt(c[0], c[1], d / pinch.d); }
    pinch = { d: Math.max(d, 1), c }; dragged = true;
    return;
  }
  const r = canvas.getBoundingClientRect(), moved = Math.hypot(p[0] - last[0], p[1] - last[1]) * Math.min(r.width / canvas.width, r.height / canvas.height);
  if (!dragged && moved < 5) return;                 // a few px of jitter is still a click
  dragged = true; canvas.style.cursor = "grabbing";
  zoom.dx += p[0] - last[0]; zoom.dy += p[1] - last[1]; pointers.set(event.pointerId, p); draw();
});
function pointerEnd(event) {
  pointers.delete(event.pointerId); pinch = null;
  if (!pointers.size) canvas.style.cursor = "";
}
canvas.addEventListener("pointerup", pointerEnd);
canvas.addEventListener("pointercancel", pointerEnd);
$("map-reset").onclick = () => { Object.assign(zoom, { k: 1, dx: 0, dy: 0 }); draw(); };

canvas.onclick = (event) => {
  if (!view) return;
  if (dragged) { dragged = false; return; }          // the end of a drag or pinch, not a pick
  const [u, v] = canvasPoint(event);
  const place = { floor, position: [view.x0 + (u - view.ox) / view.scale, view.y0 + (view.oy - v) / view.scale] };
  const pick = document.querySelector("input[name=pick]:checked").value;
  if (pick === "start") start = place; else if (pick === "goal2") goal2 = place; else goal = place;
  route = null; $("run").disabled = true; $("segments").replaceChildren();
  if (mode === "real") realRouteVersion = -1;
  places(); draw(); if (mode === "real") realButtons();
};

const request = () => ({ scene, start, goal, localization: $("localization").value, policy: $("policy").value });

function describe(r) {
  $("nav-status").textContent = `路线 ${r.floors.join(" → ")}：${r.distance_m.toFixed(1)} m，爬升/下降 ${r.climb_m.toFixed(1)} m`;
  $("segments").replaceChildren(...r.segments.map((s) => {
    const li = document.createElement("li");
    li.textContent = s.type === "floor" ? `${s.floor} 层内行走 ${s.distance_m.toFixed(1)} m`
      : `${s.kind === "stairs" ? "楼梯" : s.kind} ${s.connector}：${s.from_floor} → ${s.to_floor}（${s.direction === "up" ? "上" : "下"} ${Math.abs(s.rise_m).toFixed(1)} m，踏步 ${(s.riser * 100).toFixed(0)} cm）`;
    return li;
  }));
}

$("plan").onclick = async () => {
  try {
    if (!start || !goal) throw new Error("请先设置起点和终点");
    route = await api("/api/multifloor/plan", request());
    describe(route);
    $("run").disabled = !building().simulated;
  } catch (error) { route = null; $("run").disabled = true; $("segments").replaceChildren(); $("nav-status").textContent = "无法规划：" + error.message; }
  draw();
};
$("default").onclick = () => {
  const r = defaultRoute();
  if (!r) { $("nav-status").textContent = "这个场景里没有当前策略能走的跨层路线：" + refusedText(); return; }
  start = r.start; goal = r.goal; places(); $("plan").onclick();
};
$("policy").onchange = () => { route = null; $("run").disabled = true; $("segments").replaceChildren(); limitNote(); draw(); };
$("run").onclick = async () => {
  try {
    const state = await api("/api/multifloor/run", request());
    route = state.plan; replay = null; describe(route);
    $("run-status").textContent = "正在启动仿真…";
    $("run").disabled = true; $("cancel").disabled = false; poll();
  } catch (error) { $("run-status").textContent = "无法运行：" + error.message; }
};
$("cancel").onclick = async () => { try { await api("/api/multifloor/cancel", {}); } catch (error) { $("run-status").textContent = error.message; } };

const MODES = { walk: "行走", align: "对准楼梯", stairs: "楼梯上", backoff: "后退重试" };
async function poll() {
  clearTimeout(timer);
  if (mode !== "sim") { timer = setTimeout(poll, 2000); return; }
  let state;
  try { state = await api("/api/multifloor/status"); } catch (error) { timer = setTimeout(poll, 2000); return; }
  if (mode !== "sim") { timer = setTimeout(poll, 2000); return; }
  const busy = ["starting", "loading", "running"].includes(state.status);
  $("cancel").disabled = !busy;
  if (busy) {
    if (state.position) {
      live = { position: state.position, floor: state.floor || null, near: nearestFloors(state.position[2] - 0.4) };
      if (state.floor && state.floor !== floor && live.followed !== state.floor) { floor = state.floor; tabs(); }
    }
    $("run-status").textContent = state.status === "running"
      ? `仿真 ${state.sim_seconds.toFixed(0)} s · ${state.floor || "楼梯上"} · ${MODES[state.mode] || state.mode} · 进度 ${(state.progress * 100).toFixed(0)}%`
      : "正在加载场景…";
    draw(); timer = setTimeout(poll, 400); return;
  }
  live = null;
  if (state.status === "completed" || state.status === "failed") {
    $("run-status").textContent = state.message || state.status;
    if (state.recording_url) { await recordings(); show(state.run_id); }
  } else if (state.status === "cancelled") $("run-status").textContent = state.message;
  $("run").disabled = !(route && building().simulated);
  draw();
}

async function recordings() {
  const items = await api("/api/multifloor/recordings");
  recordingScene = Object.fromEntries(items.map((r) => [r.run_id, r.scene]));
  $("recordings").replaceChildren(...(items.length ? items : [null]).map((r) => {
    const o = document.createElement("option");
    if (!r) { o.value = ""; o.textContent = "（无）"; return o; }
    o.value = r.run_id;
    o.textContent = `${new Date(r.timestamp * 1000).toLocaleString()} · ${r.scene} · ${r.floors.join("→")} · ${r.seconds.toFixed(0)} s · ${r.status === "reached" ? "到达" : r.status}`;
    return o;
  }));
  return items;
}

let track = [], recordingScene = {};
async function show(runId) {
  if (!runId) return;
  const of = recordingScene[runId];
  if (of && of !== scene && layouts[of]) { $("scene").value = of; selectScene(of); }   // a recording belongs to its scene
  const base = `/multifloor-data/${runId}/`;
  $("recordings").value = runId;
  $("video").src = base + "rollout.mp4";
  $("route-image").src = base + "route.png"; $("route-image").hidden = false;
  for (const [id, name] of [["report-link", "summary.json"], ["trajectory-link", "trajectory.json"]]) { $(id).href = base + name; $(id).hidden = false; }
  const [summary, plan] = await Promise.all([api(base + "summary.json"), api(base + "plan.json")]);
  track = await api(base + "trajectory.json");
  route = plan; describe(plan); draw();
  const loc = summary.localization_error_m ? ` · 定位误差 平均 ${(summary.localization_error_m.mean * 100).toFixed(1)} cm / 最大 ${(summary.localization_error_m.max * 100).toFixed(1)} cm` : "";
  const cell = (value, label) => `<div><strong>${value}</strong><span>${label}</span></div>`;
  $("metrics").innerHTML = cell(summary.status === "reached" ? "到达" : summary.status, summary.floors.join(" → "))
    + cell(summary.sim_seconds.toFixed(0) + " s", "仿真用时") + cell(summary.path_length_m.toFixed(1) + " m", "实走路程")
    + cell((summary.climb_m >= 0 ? "+" : "") + summary.climb_m.toFixed(2) + " m", "高度变化")
    + cell(summary.goal_error_m.toFixed(2) + " m", "终点误差") + cell(summary.max_tilt_deg.toFixed(0) + "°", "最大倾角");
  $("state").textContent = `策略：${summary.policy} · 定位：${summary.localization}${loc}`;
}
$("recordings").onchange = (event) => show(event.target.value);
$("speed").onchange = (event) => { $("video").playbackRate = Number(event.target.value); };
$("video").ontimeupdate = () => {
  if (mode !== "sim") return;
  const t = $("video").currentTime;
  $("clock").textContent = t.toFixed(2) + " s";
  if (!track.length) return;
  const frame = track[Math.min(track.length - 1, Math.round(t * 20))];
  replay = { position: frame.qpos, floor: frame.floor, near: nearestFloors(frame.qpos[2] - 0.4) };
  if (frame.floor && frame.floor !== floor) { floor = frame.floor; tabs(); }
  draw();
};

// ============================================================================== battery and compute load
const level = (v, warn, bad) => (v == null ? "" : v >= bad ? "bad" : v >= warn ? "warn" : "ok");
const pct = (v) => (v == null ? "—" : `${v.toFixed(0)}%`);
function renderLoad(robot, compute, sim, low) {
  const box = $("battery-box"), system = compute && compute.system;
  if (sim) { box.className = "battery sim"; box.replaceChildren(Object.assign(document.createElement("strong"), { textContent: "仿真" }), Object.assign(document.createElement("span"), { textContent: "电量（仿真里没有电池）" })); }
  else {
    const soc = robot && robot.battery, v = robot && robot.voltage;
    box.className = "battery " + (soc == null ? "" : soc < low ? "bad" : soc < 30 ? "warn" : "ok");
    box.replaceChildren(Object.assign(document.createElement("strong"), { textContent: soc == null ? "—" : `${soc}%` }),
      Object.assign(document.createElement("span"), { textContent: (v ? `${v.toFixed(1)} V · ` : "") + (soc != null && soc < low ? `电量低于 ${low}%，请充电` : "电量（rt/lf/lowstate）") }));
  }
  $("load-host").textContent = system ? `${sim ? "服务器" : "机器人扩展坞"}：${system.host}${system.ncores ? ` · ${system.ncores} 核` : ""}` : (sim ? "服务器" : "未连接机器人");
  const rows = [];
  if (!system) rows.push(["算力", sim ? "—" : "未连接机器人"]);
  else {
    rows.push(["CPU 总占用", pct(system.cpu) + (system.load_avg ? ` · 1 分钟负载 ${system.load_avg[0]}` : ""), level(system.cpu, 70, 90)]);
    const m = system.memory;
    rows.push(["内存", m ? `${(m.used_mb / 1024).toFixed(1)} / ${(m.total_mb / 1024).toFixed(1)} GB（${m.percent.toFixed(0)}%）` : "—", m ? level(m.percent, 80, 92) : ""]);
    const gpus = system.gpu || [];
    if (!gpus.length) rows.push(["GPU", "—"]);
    for (const g of gpus) rows.push([g.name, `${pct(g.load)}` + (g.temp != null ? ` · ${g.temp.toFixed(0)}°C` : "") + (g.memory_mb ? ` · 显存 ${(g.memory_mb[0] / 1024).toFixed(1)}/${(g.memory_mb[1] / 1024).toFixed(0)} GB` : ""), level(g.load, 80, 95)]);
    const temps = Object.entries(system.temperatures || {});
    if (temps.length) {
      const hottest = Math.max(...temps.map(([, t]) => t));
      rows.push(["温度", temps.map(([k, t]) => `${k.replace(/-therm$/, "")} ${t.toFixed(0)}°`).join(" · "), level(hottest, 75, 90)]);
    } else rows.push(["温度", "—"]);
  }
  if (!sim) {
    const st = compute && compute.step_ms;
    rows.push(["控制步耗时", st ? `中位 ${st.median} ms · p95 ${st.p95} ms · 最大 ${st.max} ms（周期 ${st.budget} ms，看门狗 500 ms）` : "—", st ? level(st.max, st.budget, 250) : ""]);
    const hz = compute ? compute.lidar_hz : null;
    rows.push(["雷达帧率", hz == null ? "—" : `${hz.toFixed(1)} 帧/秒`, hz == null ? "" : hz < 5 ? "bad" : hz < 10 ? "warn" : "ok"]);
    const dhz = compute ? compute.depth_hz : null;
    if (dhz != null) rows.push(["深度相机", `${dhz.toFixed(1)} 帧/秒`, dhz < 5 ? "bad" : dhz < 10 ? "warn" : "ok"]);
  }
  fact($("load-facts"), rows);
  const cores = system && system.cores;
  if (!cores) { $("cores").replaceChildren(); return; }
  // many cores (the server): the busiest 16; few (the Go2's 4): all of them
  let shown = cores.map((v, i) => [i, v]);
  if (shown.length > 16) shown = shown.slice().sort((a, b) => (b[1] || 0) - (a[1] || 0)).slice(0, 16);
  $("cores").replaceChildren(...(cores.length > 16 ? [Object.assign(document.createElement("div"), { textContent: `最忙的 16 核（共 ${cores.length}）`, className: "cores-note" })] : []),
    ...shown.map(([i, v]) => {
      const d = document.createElement("div"), bar = document.createElement("i"), label = document.createElement("span");
      d.className = "core"; bar.style.width = `${v || 0}%`; bar.className = level(v, 70, 90);
      label.textContent = `核${i} ${pct(v)}`; d.append(bar, label); return d;
    }));
}

let loadTimer = null;
async function simLoad() {
  clearTimeout(loadTimer);
  if (mode === "sim") {
    try { renderLoad(null, { system: await api("/api/multifloor/system") }, true); } catch (error) { renderLoad(null, null, true); }
  }
  loadTimer = setTimeout(simLoad, 2000);
}

// ============================================================================== real robot
const simState = {};
async function setMode(next) {
  if (next === mode) return;
  if (mode === "sim") Object.assign(simState, { floor, start, goal, route });
  mode = next;
  document.body.classList.toggle("real", mode === "real");
  $("mode-sim").className = mode === "sim" ? "on" : ""; $("mode-real").className = mode === "real" ? "on" : "";
  $("header-tag").textContent = mode === "real" ? "GO2 真机 · 多楼层" : "MUJOCO · GO2 · 多楼层";
  $("eyebrow").textContent = mode === "real" ? "真机部署 / 跨楼层导航" : "关节动力学 / 跨楼层导航";
  history.replaceState(null, "", mode === "real" ? "#real" : "#");
  $("segments").replaceChildren(); $("run-status").textContent = "";
  if (mode === "sim") {
    clearTimeout(realTimer);
    ({ floor, start, goal, route } = simState);
    if (!layouts[scene]) { $("nav-status").textContent = "仿真资产未准备"; return; }
    if (!floor || !floorInfo(floor)) { selectScene(scene); poll(); return; }   // the page opened in real mode
    $("nav-status").textContent = route ? "" : "点击地图选择起点和终点，然后预览路线。";
    if (route) describe(route);
    tabs(); places(); draw(); poll(); simLoad();
    return;
  }
  start = goal = goal2 = route = null; realRouteVersion = -1; realFloorSeen = null;
  $("nav-status").textContent = "先设起点：选楼层，在地图上点起点（或选激光搜索），再点终点。";
  places();
  if (!realLayout) await loadRealLayout();
  if (realLayout && realLayout.floors.length) { floor = floor && floorInfo(floor) ? floor : realLayout.floors[0].id; tabs(); draw(); }
  realPoll(); cameraTick();
}

async function loadRealLayout() {
  try {
    realLayout = await api("/api/go2real/layout");
    const s = realLayout.service, row = $("real-building");
    if (realLayout.error) { row.textContent = realLayout.error; }
    else {
      const pick = document.createElement("select");
      pick.id = "real-site";
      pick.replaceChildren(...s.sites.map((name) => Object.assign(document.createElement("option"), { value: name, textContent: name, selected: name === s.site })));
      pick.onchange = () => realAction("site", { name: pick.value }, async () => {
        realLayout = null; start = goal = goal2 = route = null; realRouteVersion = -1; places(); $("segments").replaceChildren();
        await loadRealLayout(); floor = realLayout && realLayout.floors.length ? realLayout.floors[0].id : null; if (floor) tabs();
      });
      const label = document.createElement("label");
      label.append("现场地图 ", pick);
      const named = realLayout.name && realLayout.name !== s.site ? `${realLayout.name} · ` : "";
      row.replaceChildren(label, ` ${named}${realLayout.floors.length} 层`);
    }
    realError = "";
  } catch (error) { realLayout = null; realError = error.message; }
}

const yesNo = (v) => (v ? "允许" : "不允许");
function fact(dl, rows) {
  dl.replaceChildren(...rows.flatMap(([k, v, cls]) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = k; dd.textContent = v; if (cls) dd.className = cls; return [dt, dd];
  }));
}
const vec = (v) => (v ? `(${v.map((x) => x.toFixed(2)).join(", ")})` : "—");

function realBanner() {
  const b = $("real-banner");
  if (!real) { b.className = "real-only real-banner bad"; b.innerHTML = ""; b.append("真机服务未连接：" + (realError || "…")); return; }
  const s = real.service, walk = s.walk;
  let cls = "warn", text;
  if (!real.connected) { cls = "bad"; text = s.source === "robot" ? "未连接机器人：收不到 rt/sportmodestate（检查服务的 --iface eth10、env.sh、机器人是否开机）" : "未连接机器人：这个导航服务没有接 Go2"; }
  else if (realLayout && realLayout.error) { cls = "bad"; text = realLayout.error; }
  else if (real.tripped) { cls = "bad"; text = `保护停机：${real.tripped}（需重新 ARM）`; }
  else if (real.failed) { cls = "bad"; text = real.failed; }
  else if (!real.start) text = "先设起点";
  else if (!real.located) text = real.reason || "正在用激光确定起点";
  else if (real.running && real.blocked) { cls = "bad"; text = `${real.blocked}（等待；障碍移开后自动继续）`; }
  else if (real.running && walk && real.armed) {
    cls = real.obstacle ? "warn" : "ok";
    text = `导航中 · ${real.floor || "楼梯上"} · 进度 ${((real.progress || 0) * 100).toFixed(0)}% · ${real.reason || "行走"}`;
  } else if (real.running) text = `演练中 · 会发送 ${vec(real.wanted)}，实际不发送 · ${real.reason}`;
  else if (real.finished) { cls = "ok"; text = "已到达"; }
  else text = real.reason || "待命";
  const r = real.robot;
  if (real.connected && r && r.battery != null && r.battery < s.low_battery) { cls = "bad"; text = `电量低 ${r.battery}%（低于 ${s.low_battery}%）· ` + text; }
  b.className = "real-only real-banner " + cls;
  const dog = s.watchdog ? (real.watchdog.problem ? "看门狗：" + real.watchdog.problem : "看门狗正常") : "看门狗：" + (s.watchdog_note || "无");
  const small = document.createElement("small");
  small.textContent = `${walk ? "可行走（--allow-walk）" : "演练模式：不发送任何指令"} · `
    + `楼梯 ${yesNo(s.allow_stairs)} · 下楼 ${yesNo(s.allow_down)} · ${real.armed ? "已 ARM" : "未 ARM"} · ${dog}`;
  b.replaceChildren(text, small);
}

function realFacts() {
  const r = real.connected ? real.robot : null, rows = [];
  if (!r) rows.push(["状态", "未连接机器人", "bad"]);
  else {
    if (r.age_s !== undefined) rows.push(["状态延迟", `${(r.age_s * 1000).toFixed(0)} ms`, r.age_s > 0.5 ? "bad" : "ok"]);
    if (r.mode !== undefined) rows.push(["运动模式 mode", String(r.mode)]);
    if (r.error_code != null) {
      const ok = real.service.walk_states.includes(r.error_code);
      rows.push(["运控状态 error_code", `${r.error_code} ${real.service.motion_states[r.error_code] || "（未知编号）"} · ${ok ? "可行走" : "不可行走"}`, ok ? "ok" : "warn"]);
    }
    if (r.body_height != null) rows.push(["机身高度", `${r.body_height.toFixed(2)} m`, r.body_height < 0.25 ? "warn" : "ok"]);
    rows.push(["能否 ARM", r.not_ready ? r.not_ready : "可以（状态、机身高度、电量都满足）", r.not_ready ? "warn" : "ok"]);
    if (r.battery !== undefined) rows.push(["电量", `${r.battery}%` + (r.voltage ? ` · ${r.voltage.toFixed(1)} V` : ""), r.battery < real.service.low_battery ? "bad" : r.battery < 30 ? "warn" : "ok"]);
    if (r.rpy_deg) rows.push(["横滚 / 俯仰", `${r.rpy_deg[0].toFixed(1)}° / ${r.rpy_deg[1].toFixed(1)}°`]);
    if (r.odometry) rows.push(["里程计 xyz", vec(r.odometry)]);
  }
  const s = real.service;
  rows.push(["看门狗", s.watchdog ? (real.watchdog.problem || "正常") : (s.watchdog_note || "无"), s.watchdog && real.watchdog.problem ? "bad" : ""]);
  rows.push(["网页心跳", `${real.heartbeat_age_s.toFixed(1)} s 前（${s.heartbeat_s > 0 ? `超过 ${s.heartbeat_s} s 停止` : "保护已关闭：网页断开不会停"}）`]);
  fact($("robot-facts"), rows);
  const n = [];
  n.push(["起点", real.start ? `${real.start.floor} ` + (real.start.position ? vec(real.start.position) : "整层搜索") + (real.start.search_radius ? ` 附近 ${real.start.search_radius} m` : "") : "未设"]);
  n.push(["定位", real.located ? "已确定" : real.start ? (real.init ? real.init.why || "搜索中" : "搜索中") : "—", real.located ? "ok" : "warn"]);
  if (real.pose) n.push(["位姿", `${real.floor || "楼梯上"} (${real.pose[0].toFixed(2)}, ${real.pose[1].toFixed(2)}, ${real.pose[2].toFixed(2)}) ${deg(real.pose[3]).toFixed(0)}°`]);
  if (real.relocalized) n.push(["激光重定位", `${real.relocalized.accepted}/${real.relocalized.scans} 次被采用` + (real.relocalized.matcher === "3d" ? " · 3D 点云配准（GICP）" : real.relocalized.matcher === "2d" ? " · 2D 墙体切片" : "")]);
  n.push(visionFact(real.vision, s.vision));
  if (real.lidar && real.lidar.ground_below_m != null) n.push(["地面高度", `点云实测地面在机身下 ${real.lidar.ground_below_m.toFixed(2)} m（切片按 ${real.lidar.body_height_used.toFixed(2)} m 计算）`, Math.abs(real.lidar.ground_below_m - real.lidar.body_height_used) > 0.1 ? "warn" : ""]);
  n.push(["目的地", real.goal ? fmt(real.goal) : "未设"]);
  n.push(["阶段", `${real.mode || "—"}${real.progress != null ? ` · ${(real.progress * 100).toFixed(0)}%` : ""}`]);
  n.push(["原因", real.reason || "—"]);
  if (real.message) n.push(["跟随器", real.message]);
  n.push(["想发送", vec(real.wanted)]);
  n.push(["实际发送", vec(real.sent), real.sent && real.sent.some((v) => v) ? "ok" : ""]);
  if (real.obstacle) {
    const o = real.obstacle, src = { lidar: "雷达", depth: "相机" }[o.source] || "";
    const d = o.distance == null ? "—" : `${o.distance.toFixed(2)} m`;
    n.push(["障碍", `${src ? src + " · " : ""}${o.kind} ${o.state} · ${d}`, "warn"]);
  }
  if (real.blocked) n.push(["绕行", real.blocked, "bad"]);
  else if (real.detour) n.push(["绕行", `正在绕行（${real.detour.length.toFixed(1)} m，紫色虚线）`, "warn"]);
  if (real.sweep) n.push(["转向检查", real.sweep, "warn"]);
  if (real.local_map) n.push(["局部地图", `${real.local_map.cells.length} 个障碍格 · 膨胀 ${real.local_map.inflate_m.toFixed(2)} m · 记忆 ${real.local_map.memory_s.toFixed(0)} s`]);
  if (real.step_ms != null) n.push(["控制步耗时", `${real.step_ms} ms`, real.step_ms > 250 ? "bad" : ""]);
  fact($("nav-facts"), n);
  $("events").replaceChildren(...real.events.slice().reverse().map((e) => { const li = document.createElement("li"); li.textContent = `${e.time} ${e.text}`; return li; }));
}

// the front camera against the site's visual map: who settled the start, and the last check of the lidar pose
function visionFact(v, enabled) {
  if (!enabled || !v) return ["相机定位", "未启用（这个现场没有视觉地图，或没有相机）"];
  if (v.error) return ["相机定位", v.error, "bad"];
  if (!v.ready) return ["相机定位", "正在加载视觉地图…", "warn"];
  if (v.kind === "start") {
    return v.ok
      ? ["相机定位", `从激光的 ${v.inliers.length} 个候选中选定第 ${v.best + 1} 个（内点 ${v.inliers.join(" / ")}）`, "ok"]
      : ["相机定位", `未能分辨激光的候选（内点 ${(v.inliers || []).join(" / ")}）`, "warn"];
  }
  if (v.kind === "track") {
    if (!v.ok) return ["相机定位", `这次没有定上（${v.why || `内点 ${v.inliers}`}）${v.busy ? " · 计算中" : ""}`, v.why ? "warn" : ""];
    return [
      "相机定位",
      `(${v.x.toFixed(2)}, ${v.y.toFixed(2)}) ${deg(v.yaw).toFixed(0)}° · 与激光差 ${v.dist.toFixed(2)} m / ${v.turn_deg.toFixed(0)}° · 内点 ${v.inliers} · ${v.ms} ms`,
      v.agree ? "ok" : "bad",
    ];
  }
  return ["相机定位", v.busy ? "计算中…" : "待命", ""];
}

function realButtons() {
  const s = real && real.service, walk = s && s.walk, running = real && real.running;
  const target = goal || (real && real.goal);
  const ready = !!(real && real.connected && realLayout && !realLayout.error);   // a robot and a site map
  $("arm").disabled = !(ready && walk && !real.armed && real.located);
  $("arm").classList.toggle("on", !!(real && real.armed));
  $("arm").title = !walk ? "服务以演练模式启动（未加 --allow-walk），不能 ARM" : "";
  $("go").disabled = !(ready && real.located && target && !running && (!walk || real.armed));
  $("go").textContent = walk ? "开始导航" : "开始演练";
  $("disarm").disabled = !(real && real.armed);
  $("set-start").disabled = !!running || !ready;
  $("relocalize").disabled = !ready;
  $("real-plan").disabled = !ready || !goal;
  $("real-clear").disabled = !real || !!running;
}

function chip(value, label, cls) {
  const d = document.createElement("div"), b = document.createElement("b"), sp = document.createElement("span");
  d.className = "chip " + (cls || ""); b.textContent = value; sp.textContent = label; d.append(b, sp); return d;
}
function realChips() {
  const box = $("chips");
  if (!real) { box.replaceChildren(chip("未连接", "导航服务", "bad")); return; }
  const s = real.service, r = real.connected ? real.robot : null, c = real.connected ? real.compute : null;
  const sys = c && c.system, temps = sys ? Object.values(sys.temperatures || {}) : [];
  const hot = temps.length ? Math.max(...temps) : null;
  const items = [chip(real.connected ? "已连接" : "未连接", "机器人", real.connected ? "ok" : "bad")];
  if (real.connected) {
    items.push(chip(real.located ? `${real.floor || "楼梯上"}` + (real.pose ? ` (${real.pose[0].toFixed(1)}, ${real.pose[1].toFixed(1)})` : "") : real.start ? "搜索中" : "未设起点",
      real.located && real.relocalized ? `定位 · 重定位 ${real.relocalized.accepted}/${real.relocalized.scans}` : "定位", real.located ? "ok" : "warn"));
    items.push(chip(r && r.battery != null ? `${r.battery}%` : "—", r && r.voltage ? `电量 · ${r.voltage.toFixed(1)} V` : "电量",
      r && r.battery != null ? (r.battery < s.low_battery ? "bad" : r.battery < 30 ? "warn" : "ok") : ""));
    const hz = c && c.lidar_hz;
    items.push(chip(hz != null ? `${hz.toFixed(0)} Hz` : "—", "雷达", hz == null ? "" : hz < 5 ? "bad" : hz < 10 ? "warn" : "ok"));
    const cam = c && c.camera_hz;
    items.push(chip(!s.camera ? "无" : cam ? `${cam.toFixed(0)} fps` : "—", "相机", !s.camera ? "" : cam ? "ok" : ""));
    items.push(chip(sys && sys.cpu != null ? `${sys.cpu.toFixed(0)}%` : "—", "CPU（4 核）", sys ? level(sys.cpu, 70, 90) : ""));
    items.push(chip(hot != null ? `${hot.toFixed(0)}°C` : "—", "最高温度", hot != null ? level(hot, 75, 90) : ""));
    const st = c && c.step_ms;
    items.push(chip(st ? `${st.max} ms` : "—", "控制步最长", st ? level(st.max, st.budget, 250) : ""));
    if (r && r.error_code != null) {
      const ok = s.walk_states.includes(r.error_code);
      items.push(chip(`${r.error_code} ${s.motion_states[r.error_code] || "未知"}`, ok ? "运控状态 · 可行走" : "运控状态 · 不可行走", ok ? "ok" : "warn"));
    }
  }
  items.push(chip(!s.walk ? "演练" : real.armed ? "已 ARM" : "未 ARM", s.walk ? "可行走" : "不发任何指令", real.armed ? "warn" : ""));
  box.replaceChildren(...items);
}

// live front camera: one picture at a time, only while it is on screen (the service grabs only while asked)
let cameraTimer = null, cameraBusy = false;
function cameraVisible() { return mode === "real" && pane !== "map" && !document.hidden && real && real.connected && real.service.camera; }
// H.264 from go2_video_stream.py (port 8793 of the same host: the dock) when it answers, at 1.5 kbit/s and less
// instead of ~6.7 Mbit/s of JPEG; else (no video process, the page reached through a proxy, no MSE) the pictures
const VIDEO_BASE = `${location.protocol}//${location.hostname}:8793`;
let h264 = null, h264State = "untried";             // the player; untried | loading | ready | none
function h264Load() {
  if (h264State !== "untried") return;
  h264State = "loading";
  fetch(VIDEO_BASE + "/stats", { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error("HTTP " + r.status))))
    .then(() => {
      const s = document.createElement("script");
      s.src = VIDEO_BASE + "/player.js";
      s.onload = () => { h264State = window.Go2Video && Go2Video.supported ? "ready" : "none"; cameraTick(); };
      s.onerror = () => { h264State = "none"; };
      document.head.appendChild(s);
    })
    .catch(() => { h264State = "none"; });
}
function h264Stop() { if (h264 && h264.running) h264.stop(); $("camera-video").hidden = true; }
function cameraTick() {
  clearTimeout(cameraTimer);
  if (!cameraVisible()) {
    h264Stop();
    $("camera-empty").hidden = false; $("camera").hidden = true;
    $("camera-empty").textContent = real && real.connected && !real.service.camera ? "这台机器人没有开相机（--camera-hz 0）" : real && !real.connected ? "未连接机器人" : "无画面";
    cameraTimer = setTimeout(cameraTick, 1000); return;
  }
  h264Load();
  if (h264State === "loading") { cameraTimer = setTimeout(cameraTick, 200); return; }
  if (h264State === "ready") {                       // the video plays by itself; no JPEG polling next to it
    const v = $("camera-video");
    if (!h264) h264 = Go2Video.attach(v, VIDEO_BASE, (text) => { $("camera-note").textContent = text; });
    else if (!h264.running) h264.start();
    v.hidden = false; $("camera").hidden = true;
    $("camera-empty").hidden = h264.info.fps > 0;
    if (!h264.info.fps) $("camera-empty").textContent = "视频连接中…";
    cameraTimer = setTimeout(cameraTick, 1000); return;
  }
  if (cameraBusy) { cameraTimer = setTimeout(cameraTick, 100); return; }
  cameraBusy = true;
  const img = $("camera"), t0 = performance.now();
  img.onload = () => { cameraBusy = false; img.hidden = false; $("camera-empty").hidden = true; $("camera-note").textContent = ""; cameraTimer = setTimeout(cameraTick, Math.max(0, 200 - (performance.now() - t0))); };
  img.onerror = () => { cameraBusy = false; img.hidden = true; $("camera-empty").hidden = false; $("camera-empty").textContent = "无画面"; cameraTimer = setTimeout(cameraTick, 1000); };
  img.src = "/api/go2real/camera.jpg?t=" + Date.now();
}
let pane = "both";
for (const b of document.querySelectorAll("#view-switch button")) {
  b.onclick = () => {
    pane = b.dataset.view;
    document.querySelectorAll("#view-switch button").forEach((x) => x.classList.toggle("on", x === b));
    document.body.classList.toggle("view-map", pane === "map"); document.body.classList.toggle("view-camera", pane === "camera");
    draw(); cameraTick();
  };
}
$("show-lidar").onchange = draw;
$("show-local").onchange = draw;

async function realPoll() {
  clearTimeout(realTimer);
  if (mode !== "real" || document.hidden) return;              // a hidden page is no heartbeat (see realHidden)
  try {
    if (!realLayout) await loadRealLayout();
    if (!realLayout) throw new Error(realError);
    real = await api("/api/go2real/state");
    realError = "";
    if (goal2 && samePlace(real.goal, goal2)) { goal = goal2; goal2 = null; places(); draw(); }   // on to goal 2
    if (real.route_version !== realRouteVersion) {
      const r = await api("/api/go2real/route");
      realRouteVersion = r.version;
      if (r.route) { route = r.route; describe(route); } else if (!goal) { route = null; $("segments").replaceChildren(); }
      if (r.goal && !goal) { goal = r.goal; places(); }
    }
    if (real.floor && real.floor !== realFloorSeen) {            // follow the robot to its floor once per change
      realFloorSeen = real.floor;
      if (real.floor !== floor && floorInfo(real.floor)) { floor = real.floor; tabs(); }
    }
    realFacts();
    realChips();
    if (real.connected) renderLoad(real.robot, real.compute, false, real.service.low_battery);
    else renderLoad(null, null, false, real.service.low_battery);
  } catch (error) { real = null; realError = error.message; renderLoad(null, null, false, 20); realChips(); }
  realBanner(); realButtons(); draw();
  realTimer = setTimeout(realPoll, 300);
}

async function realAction(name, body, after) {
  try {
    const result = await api("/api/go2real/" + name, body || {});
    $("run-status").textContent = "";
    if (after) after(result);
  } catch (error) { $("run-status").textContent = error.message; }
  realPoll();
}

$("start-mode").onchange = () => {
  const m = $("start-mode").value;
  $("yaw-label").hidden = m !== "pose"; $("radius-label").hidden = m !== "near"; draw();
};
$("start-yaw").oninput = draw;
$("set-start").onclick = () => {
  const m = $("start-mode").value;
  if (m !== "floor" && (!start || start.floor !== floor)) { $("run-status").textContent = "先选“点击设起点”，在当前楼层地图上点起点"; return; }
  const body = m === "floor" ? { floor, position: null }
    : m === "near" ? { floor, position: start.position, search_radius: Number($("start-radius").value) }
      : { floor, position: start.position, yaw_deg: Number($("start-yaw").value) };
  realAction("start", body, () => { if (m === "floor") start = null; route = null; realRouteVersion = -1; places(); $("segments").replaceChildren(); });
};
// one click: forget the pose and search the whole floor whose map is shown (2026-12-01: was the robot's floor
// first, but after a fall or a carry that floor is stale; the operator picks the floor tab); the service disarms
// and stops the robot first
$("relocalize").onclick = () => {
  const f = floor;
  if (!f) { $("run-status").textContent = "先选楼层"; return; }
  if (real && real.armed && !confirm(`全局重定位会解除 ARM、停止当前导航，并在 ${f} 整层重新搜索位置。继续？`)) return;
  realAction("start", { floor: f, position: null }, () => {
    start = null; route = null; realRouteVersion = -1; places(); $("segments").replaceChildren();
    $("run-status").textContent = `在 ${f} 整层重新定位中：请让机器人原地慢转一圈`;
  });
};
$("real-plan").onclick = () => {
  if (!goal) { $("run-status").textContent = "先在地图上点终点"; return; }
  const body = { goal };
  if (!(real && real.located) && start) body.start = { floor: start.floor, position: start.position };
  realAction("plan", body, (r) => { route = r; describe(r); draw(); });
};
$("real-clear").onclick = () => realAction("clear", {}, () => { goal = goal2 = null; route = null; places(); $("segments").replaceChildren(); });
$("arm").onclick = () => {
  if (!confirm("确认：机器人已站立、周围无人、遥控器在手？ARM 后点“开始导航”机器人就会走。")) return;
  realAction("arm", { confirm: real.service.arm_word });
};
$("go").onclick = () => {
  const target = goal || (real && real.goal);
  if (!target) { $("run-status").textContent = "先在地图上点终点"; return; }
  realFloorSeen = null;                                       // show the robot's floor again
  realAction("go", goal2 && !samePlace(goal2, target) ? { goal: target, then: [goal2] } : { goal: target });
};
$("stop").onclick = () => realAction("stop");
$("disarm").onclick = () => realAction("disarm");
document.addEventListener("keydown", (event) => {
  if (mode !== "real" || event.code !== "Space" || ["INPUT", "SELECT", "TEXTAREA"].includes(event.target.tagName)) return;
  event.preventDefault();
  realAction("stop");
});
// A hidden or closing page cannot watch the robot: stop it (a beacon survives the page going away) and stop
// polling, so that the service's heartbeat runs out (browsers keep timers of hidden tabs alive at ~1 Hz, faster than
// the heartbeat). Visible again: polling resumes, the robot stays stopped until 开始导航 is pressed again.
function realHidden() {
  if (mode !== "real") return;
  clearTimeout(realTimer);
  if (real && (real.armed || real.running)) {
    const body = JSON.stringify({ hidden: true });
    let sent = false;
    try { sent = navigator.sendBeacon("/api/go2real/stop", body); } catch (error) { sent = false; }
    if (!sent) fetch("/api/go2real/stop", { method: "POST", body, keepalive: true }).catch(() => {});
  }
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) realHidden();
  else if (mode === "real") realPoll();
});
window.addEventListener("pagehide", realHidden);
$("mode-sim").onclick = () => setMode("sim");
$("mode-real").onclick = () => setMode("real");

(async () => {
  let simOk = false;
  try {
    layouts = await api("/api/multifloor/layout");
    $("scene").replaceChildren(...Object.entries(layouts).map(([name, b]) => { const o = document.createElement("option"); o.value = name; o.textContent = `${name} · ${b.name || ""} · ${b.floors.length} 层`; return o; }));
    $("scene").onchange = (event) => selectScene(event.target.value);
    selectScene(Object.keys(layouts)[0]);
    simOk = true;
  } catch (error) { $("nav-status").textContent = "多楼层资产未准备：" + error.message; }
  if (!simOk) $("mode-sim").disabled = true;               // e.g. the page served by the robot's own service
  if (location.hash === "#real" || !simOk) { await setMode("real"); }
  simLoad();
  if (simOk) {
    try { const items = await recordings(); if (items.length && mode === "sim") show(items[0].run_id); } catch (error) { /* no recordings */ }
    poll();
  }
})();
