"use strict";
(() => {
  const el = (id) => document.getElementById(id);
  const canvas = el("navigation-map");
  let layout = null,
    route = null,
    busy = false,
    planning = false,
    sequence = 0,
    followed = "",
    state = {},
    pose = null,
    polling = false,
    submitting = false,
    restored = false,
    statusSignature = "";
  async function api(path, payload) {
    const response = await fetch(
      "/api/navigation/" +
        path +
        "?" +
        new URLSearchParams({
          scene: new URLSearchParams(location.search).get("scene") || "",
        }),
      {
        ...(payload === undefined
          ? {}
          : {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload),
            }),
        signal: AbortSignal.timeout(path === "cancel" ? 20000 : 35000),
      },
    );
    const value = await response.json();
    if (!response.ok) throw new Error(value.error || "导航请求失败");
    return value;
  }
  function controls() {
    el("navigation-run").disabled = busy || planning || !route;
    el("navigation-plan").disabled = busy || planning;
    el("navigation-cancel").disabled = !busy || submitting;
    el("navigation-x").disabled = el("navigation-z").disabled = busy;
  }
  function projection() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      pad = 25;
    const [[minX, minZ], [maxX, maxZ]] = layout.bounds;
    const scale = Math.min(
      (w - 2 * pad) / (maxX - minX),
      (h - 2 * pad) / (maxZ - minZ),
    );
    const ox = (w - (maxX - minX) * scale) / 2,
      oz = (h - (maxZ - minZ) * scale) / 2;
    return {
      scale,
      point: (p) => [ox + (p[0] - minX) * scale, oz + (p[2] - minZ) * scale],
      world: (x, y) => [(x - ox) / scale + minX, (y - oz) / scale + minZ],
    };
  }
  function draw() {
    if (!layout || !canvas.clientWidth) return;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(canvas.clientWidth * ratio);
    canvas.height = Math.round(canvas.clientHeight * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.fillStyle = "#e8e8e2";
    ctx.fillRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    const { point, scale } = projection(),
      vertices = layout.navmesh.vertices;
    ctx.fillStyle = "#b7d6bd";
    for (const face of layout.navmesh.triangles) {
      ctx.beginPath();
      face.forEach((v, i) => {
        const [x, y] = point(vertices[v]);
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.closePath();
      ctx.fill();
    }
    ctx.fillStyle = "#5b6260";
    for (const [x, z] of layout.occupied_cells) {
      const p = point([x * layout.cell_size_m, 0, z * layout.cell_size_m]);
      ctx.fillRect(
        p[0],
        p[1],
        Math.max(1, layout.cell_size_m * scale),
        Math.max(1, layout.cell_size_m * scale),
      );
    }
    function line(points, color, width, dash = []) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      points.forEach((p, i) => {
        const [x, y] = point(p);
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }
    function dot(p, color, label) {
      const [x, y] = point(p);
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.font = "12px sans-serif";
      ctx.fillStyle = "#18231f";
      ctx.fillText(label, x + 9, y - 9);
    }
    line(layout.slam_trajectory, "#708b94", 1, [3, 4]);
    if (route) {
      line(route.path, "#f57b18", 3);
      dot(route.goal, "#f57b18", "终点");
    }
    dot(layout.start, "#2278bb", "起点");
    if (pose) dot(pose, "#b44594", "机器人");
    ctx.fillStyle = "#424a44";
    ctx.font = "11px sans-serif";
    ctx.fillText("X →   Z ↓   ·  Y 向上", 12, 18);
    ctx.fillRect(15, canvas.clientHeight - 20, scale, 2);
    ctx.fillText("1 m", 15, canvas.clientHeight - 25);
  }
  async function preview(goal) {
    if (busy) return;
    const ticket = ++sequence;
    planning = true;
    route = null;
    controls();
    draw();
    el("navigation-status").textContent = "正在验证终点与可达路线…";
    try {
      const result = await api("plan", { goal });
      if (ticket !== sequence) return;
      route = result;
      el("navigation-goal").textContent =
        `路线 ${result.distance_m.toFixed(2)} m · 地面 Y=${result.goal[1].toFixed(2)} m · 吸附 ${(result.snap_distance_m * 100).toFixed(1)} cm`;
      el("navigation-status").textContent = "终点可达，点击「运行仿真」。";
    } catch (e) {
      if (ticket !== sequence) return;
      el("navigation-goal").textContent = "终点无效";
      el("navigation-status").textContent = e.message;
    } finally {
      if (ticket === sequence) {
        planning = false;
        controls();
        draw();
      }
    }
  }
  canvas.addEventListener("click", (event) => {
    if (!layout || busy) return;
    const rect = canvas.getBoundingClientRect(),
      goal = projection().world(
        event.clientX - rect.left,
        event.clientY - rect.top,
      );
    el("navigation-x").value = goal[0].toFixed(3);
    el("navigation-z").value = goal[1].toFixed(3);
    preview(goal);
  });
  function inputChanged() {
    sequence++;
    planning = false;
    route = null;
    el("navigation-goal").textContent = "坐标已修改，请预览路线";
    controls();
    draw();
  }
  el("navigation-x").addEventListener("input", inputChanged);
  el("navigation-z").addEventListener("input", inputChanged);
  el("navigation-plan").onclick = () => {
    if (!el("navigation-x").value || !el("navigation-z").value) {
      el("navigation-status").textContent = "请输入 X、Z 坐标或点击地图";
      return;
    }
    preview([
      Number(el("navigation-x").value),
      Number(el("navigation-z").value),
    ]);
  };
  el("navigation-run").onclick = async () => {
    if (!route || busy) return;
    busy = true;
    submitting = true;
    controls();
    pose = null;
    el("navigation-status").textContent = "正在启动仿真…";
    try {
      state = await api("run", { goal: [route.clicked[0], route.clicked[2]] });
      submitting = false;
      statusSignature = "";
      await poll();
    } catch (e) {
      submitting = false;
      busy = false;
      controls();
      el("navigation-status").textContent = e.message;
    }
  };
  el("navigation-cancel").onclick = async () => {
    el("navigation-cancel").disabled = true;
    el("navigation-status").textContent = "正在停止…";
    try {
      state = await api("cancel", {});
      await poll();
    } catch (e) {
      el("navigation-status").textContent = e.message;
      controls();
    }
  };
  async function poll() {
    if (polling || !layout || submitting) return;
    polling = true;
    try {
      state = await api("status");
      busy = ["starting", "running"].includes(state.status);
      if (state.plan && (busy || !restored)) {
        route = state.plan;
        draw();
      }
      restored = true;
      if (state.session_id && state.session_id !== followed) {
        followed = state.session_id;
        window.dispatchEvent(
          new CustomEvent("navigation-session", { detail: followed }),
        );
      }
      const signature = JSON.stringify([
        state.run_id,
        state.status,
        state.steps,
        state.message,
      ]);
      if (state.status !== "idle" && signature !== statusSignature) {
        const labels = {
          starting: "正在启动仿真",
          running: "正在导航",
          completed: "已到达终点",
          cancelled: "已停止",
          failed: "仿真失败",
        };
        el("navigation-status").textContent =
          `${labels[state.status] || state.status}${state.steps != null ? " · " + state.steps + " 步" : ""}${state.message ? " · " + state.message : ""}`;
      }
      statusSignature = signature;
      controls();
    } catch (e) {
      el("navigation-status").textContent = "无法读取仿真状态：" + e.message;
    } finally {
      polling = false;
    }
  }
  window.addEventListener("navigation-pose", (e) => {
    const d = e.detail;
    if (d.session_id === followed) {
      pose = d.pose?.position || d.trajectory?.at(-1) || null;
      draw();
    }
  });
  new ResizeObserver(draw).observe(canvas);
  (async () => {
    try {
      const data = await api("layout");
      if (!data.enabled) return;
      layout = data;
      el("navigation-panel").hidden = false;
      el("navigation-scene").textContent = layout.scene;
      el("navigation-sensors").textContent = layout.sensor_mode || "";
      el("navigation-limits").textContent = layout.limitations;
      el("navigation-status").textContent =
        "点击绿色区域选择终点，然后预览并运行。";
      draw();
      await poll();
      setInterval(poll, 1000);
    } catch (e) {
      el("navigation-panel").hidden = false;
      el("navigation-status").textContent = "布局加载失败：" + e.message;
    }
  })();
})();
