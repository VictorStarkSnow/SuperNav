(async () => {
  const ROBOT = document.body.dataset.robot === "g1" ? "g1" : "go2",
    LABEL = ROBOT === "g1" ? "G1" : "Go2",
    DATA = "/" + ROBOT + "-data/";
  const $ = (s) => document.querySelector(s),
    video = $("#video"),
    nav = $("#navigation"),
    nc = nav.getContext("2d"),
    map = $("#map"),
    ctx = map.getContext("2d"),
    jc = $("#joints").getContext("2d");
  let liveRun = null,
    liveSequence = -1;
  let layout,
    goal,
    obstacles = [],
    plan = null,
    summary = null,
    states = [],
    loadedRun = "",
    busy = false,
    manualRecording = false,
    livePosition = null;
  async function api(path, body) {
    const r = await fetch(
      "/api/" + ROBOT + "/" + path,
      body
        ? {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          }
        : {},
    );
    const d = await r.json();
    if (!r.ok) throw Error(d.error || "请求失败");
    return d;
  }

  async function liveCamera() {
    if (ROBOT === "g1" && liveRun) {
      try {
        const prefix = DATA + liveRun + "/",
          response = await fetch(prefix + "live.json", { cache: "no-store" });
        if (response.ok) {
          const frame = await response.json();
          if (frame.sequence !== liveSequence) {
            const img = $("#live-camera");
            img.src = frame.image;
            img.hidden = false;
            liveSequence = frame.sequence;
          }
          const phase = $("#live-status").dataset.phase;
          $("#live-status").textContent =
            `${phase === "running" ? "同步渲染中" : "最近相机帧（" + phase + "）"} · 仿真 ${frame.sim_time.toFixed(2)} s · 帧 ${frame.sequence} · 高斯渲染 ${(frame.render_seconds * 1000).toFixed(0)} ms`;
        } else $("#live-status").textContent = "等待本次运行的首帧…";
      } catch (e) {
        $("#live-status").textContent = "相机连接中断：" + e.message;
      }
    }
    setTimeout(liveCamera, 150);
  }
  if (ROBOT === "g1") liveCamera();

  const payload = () => ({
    goal: [Number($("#goal-x").value), Number($("#goal-z").value)],
    obstacles,
  });
  function setGoal(g) {
    goal = g;
    $("#goal-x").value = g[0].toFixed(2);
    $("#goal-z").value = g[1].toFixed(2);
    invalidate();
  }
  function invalidate() {
    plan = null;
    $("#run").disabled = true;
    drawNav();
  }
  let scale = 1,
    offset = [0, 0];
  function project(p) {
    return [offset[0] + p[0] * scale, offset[1] + p[1] * scale];
  }
  function drawNav() {
    if (!layout) return;
    const [lo, hi] = layout.bounds;
    scale = Math.min(650 / (hi[0] - lo[0]), 600 / (hi[1] - lo[1]));
    offset = [25 - lo[0] * scale, 25 - lo[1] * scale];
    nc.clearRect(0, 0, 700, 650);
    nc.fillStyle = "#346856";
    for (const [i, j] of layout.cells) {
      const p = project([
        layout.origin[0] + i * layout.resolution,
        layout.origin[1] + j * layout.resolution,
      ]);
      nc.fillRect(
        p[0],
        p[1],
        Math.max(1, layout.resolution * scale),
        Math.max(1, layout.resolution * scale),
      );
    }
    for (const ob of obstacles) {
      const p = project(ob.center);
      nc.fillStyle = "#ee884b";
      nc.fillRect(
        p[0] - 0.2 * scale,
        p[1] - 0.2 * scale,
        0.4 * scale,
        0.4 * scale,
      );
      nc.strokeStyle = "#ee884b";
      nc.beginPath();
      nc.arc(...p, 0.58 * scale, 0, 2 * Math.PI);
      nc.stroke();
    }
    if (plan) {
      nc.beginPath();
      plan.path.forEach((p, i) =>
        i
          ? nc.lineTo(...project([p[0], p[2]]))
          : nc.moveTo(...project([p[0], p[2]])),
      );
      nc.strokeStyle = "#fff";
      nc.lineWidth = 2;
      nc.stroke();
    }
    for (const [p, color] of [
      [[layout.start[0], layout.start[2]], "#69baf7"],
      [goal, "#f8d075"],
      [livePosition, "#fff"],
    ]) {
      if (!p) continue;
      nc.beginPath();
      nc.arc(...project(p), 5, 0, Math.PI * 2);
      nc.fillStyle = color;
      nc.fill();
    }
  }
  nav.onclick = (e) => {
    if (!layout || busy) return;
    const rect = nav.getBoundingClientRect(),
      p = [
        (((e.clientX - rect.left) * nav.width) / rect.width - offset[0]) /
          scale,
        (((e.clientY - rect.top) * nav.height) / rect.height - offset[1]) /
          scale,
      ];
    if ($("#add-obstacle").checked) {
      if (obstacles.length >= 4) {
        $("#nav-status").textContent = "最多 4 个障碍物";
        return;
      }
      obstacles.push({ center: p, size: [0.4, 0.4] });
      invalidate();
    } else setGoal(p);
  };
  for (const id of ["#goal-x", "#goal-z"])
    $(id).oninput = () => {
      goal = payload().goal;
      invalidate();
    };
  $("#clear-obstacles").onclick = () => {
    obstacles = [];
    invalidate();
  };
  $("#default-goal").onclick = () => {
    obstacles = [];
    setGoal([layout.default_goal[0], layout.default_goal[2]]);
  };
  $("#obstacle-example").onclick = () => {
    obstacles = [{ center: [-2, -19.7], size: [0.4, 0.4] }];
    setGoal([1, -20]);
  };
  $("#plan").onclick = async () => {
    try {
      plan = await api("plan", payload());
      $("#nav-status").textContent =
        `路径 ${plan.distance_m.toFixed(2)} m，${obstacles.length} 个物理障碍物。可运行。`;
      $("#run").disabled = busy;
      drawNav();
    } catch (e) {
      $("#nav-status").textContent = e.message;
      $("#run").disabled = true;
    }
  };
  $("#run").onclick = async () => {
    try {
      const s = await api("run", payload());
      manualRecording = false;
      busy = true;
      $("#run").disabled = true;
      $("#cancel").disabled = false;
      $("#run-status").textContent = "已启动 " + LABEL + "：" + s.run_id;
    } catch (e) {
      $("#run-status").textContent = e.message;
    }
  };
  $("#cancel").onclick = async () => {
    try {
      await api("cancel", {});
      await poll();
    } catch (e) {
      $("#run-status").textContent = e.message;
    }
  };
  $("#speed").onchange = (e) => (video.playbackRate = Number(e.target.value));
  async function recording(prefix) {
    const rs = await Promise.all(
      ["summary", "trajectory"].map(async (n) => {
        const r = await fetch(prefix + n + ".json");
        if (!r.ok) throw Error("回放尚未生成");
        return r.json();
      }),
    );
    [summary, states] = rs;
    video.src = prefix + "rollout.mp4";
    video.poster = prefix + "preview.jpg";
    $("#report-link").href = prefix + "summary.json";
    $("#trajectory-link").href = prefix + "trajectory.json";
    const metrics = [
      [
        "实际路程",
        `${(summary.path_length_m ?? summary.displacement_m).toFixed(2)} m`,
      ],
      ["仿真时长", `${summary.sim_seconds.toFixed(2)} s`],
      ["最大倾斜", `${summary.max_tilt_deg.toFixed(1)}°`],
      ["结果", summary.status === "reached" ? "到达目标区" : summary.status],
    ];
    $("#metrics").replaceChildren(
      ...metrics.map(([label, value]) => {
        const d = document.createElement("div"),
          s = document.createElement("strong"),
          l = document.createElement("span");
        s.textContent = value;
        l.textContent = label;
        d.append(s, l);
        return d;
      }),
    );
  }
  async function history() {
    const items = await api("recordings"),
      select = $("#recordings"),
      value = select.value;
    select.replaceChildren(
      new Option("最近完成的仿真", ""),
      ...items.map(
        (r) =>
          new Option(
            `${r.obstacles ? "绕障" : "走廊"} · ${r.distance_m.toFixed(2)} m · ${r.seconds.toFixed(1)} s`,
            r.run_id,
          ),
      ),
    );
    select.value = value;
  }
  $("#recordings").onchange = async (e) => {
    manualRecording = true;
    const id = e.target.value;
    try {
      await recording(id ? `${DATA}${id}/` : DATA);
    } catch (err) {
      $("#run-status").textContent = err.message;
    }
  };
  async function poll() {
    try {
      const s = await api("status");
      if (ROBOT === "g1") {
        if (liveRun !== s.run_id) {
          liveSequence = -1;
          $("#live-camera").hidden = true;
        }
        liveRun = s.run_id;
        $("#live-status").dataset.phase = s.status;
      }
      livePosition = s.position ? [s.position[0], s.position[2]] : null;
      drawNav();
      busy = [
        "starting",
        "loading",
        "running",
        "rendering",
        "reached",
      ].includes(s.status);
      $("#cancel").disabled = !busy;
      $("#run").disabled = busy || !plan;
      $("#plan").disabled = busy;
      $("#run-status").textContent =
        (s.message || s.status) +
        (s.sim_seconds ? ` · 仿真 ${s.sim_seconds.toFixed(1)} s` : "") +
        (s.progress != null ? ` · ${(s.progress * 100).toFixed(0)}%` : "");
      if (
        s.status === "completed" &&
        s.run_id !== loadedRun &&
        !manualRecording
      ) {
        await recording(s.recording_url);
        loadedRun = s.run_id;
        await history();
      }
    } catch (e) {
      $("#run-status").textContent = e.message;
    }
  }
  function draw() {
    if (summary && states.length) {
      const i = Math.min(
          states.length - 1,
          Math.floor(video.currentTime * (summary.render_fps || 25)),
        ),
        s = states[i];
      $("#clock").textContent =
        `${s.t.toFixed(2)} s / ${summary.sim_seconds.toFixed(2)} s`;
      const points = states.map((s) => s.qpos),
        minX = Math.min(...points.map((p) => p[0])) - 0.6,
        maxX = Math.max(...points.map((p) => p[0])) + 0.6,
        minY = Math.min(...points.map((p) => p[1])) - 0.6,
        maxY = Math.max(...points.map((p) => p[1])) + 0.6;
      const xy = (p) => [
        40 + ((p[0] - minX) / (maxX - minX)) * 620,
        300 - ((p[1] - minY) / (maxY - minY)) * 250,
      ];
      ctx.clearRect(0, 0, 700, 350);
      function line(ps, color) {
        ctx.beginPath();
        ps.forEach((p, i) => (i ? ctx.lineTo(...xy(p)) : ctx.moveTo(...xy(p))));
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      line(points, "#51666e");
      line(points.slice(0, i + 1), "#99e4bb");
      ctx.fillStyle = "#69baf7";
      ctx.beginPath();
      ctx.arc(...xy(s.qpos), 6, 0, Math.PI * 2);
      ctx.fill();
      $("#state").textContent = `机身位置 ${s.qpos
        .slice(0, 3)
        .map((x) => x.toFixed(3))
        .join(
          ", ",
        )} m ｜ 倾斜 ${((s.tilt * 180) / Math.PI).toFixed(1)}° ｜ 接触点 ${s.ncon}`;
      jc.clearRect(0, 0, 700, 220);
      const count = s.qpos.length - 7,
        step = 650 / count;
      for (let k = 0; k < count; k++) {
        const x = 25 + k * step,
          v = s.qpos[k + 7];
        jc.fillStyle = ["#8cddc2", "#80b8e4", "#daa972"][k % 3];
        jc.fillRect(
          x,
          100 - Math.max(v, 0) * 35,
          Math.max(7, step * 0.6),
          Math.abs(v) * 35,
        );
        jc.fillStyle = "#adc1c6";
        jc.font = (count > 12 ? "9" : "12") + "px system-ui";
        const label =
          count === 29
            ? [
                "LHP",
                "LHR",
                "LHY",
                "LK",
                "LAP",
                "LAR",
                "RHP",
                "RHR",
                "RHY",
                "RK",
                "RAP",
                "RAR",
                "WY",
                "WR",
                "WP",
                "LSP",
                "LSR",
                "LSY",
                "LE",
                "LWR",
                "LWP",
                "LWY",
                "RSP",
                "RSR",
                "RSY",
                "RE",
                "RWR",
                "RWP",
                "RWY",
              ][k]
            : `${["FL", "FR", "RL", "RR"][Math.floor(k / 3)]}${["H", "T", "C"][k % 3]}`;
        jc.fillText(label, x, 195);
      }
    }
    requestAnimationFrame(draw);
  }
  draw();
  try {
    layout = await api("layout");
    setGoal([layout.default_goal[0], layout.default_goal[2]]);
    $("#nav-status").textContent = "选择目标后点击预览路径";
  } catch (e) {
    $("#nav-status").textContent = e.message;
  }
  try {
    await history();
    const id = new URLSearchParams(location.search).get("run");
    if (id && /^[a-f0-9]{32}$/.test(id)) {
      manualRecording = true;
      $("#recordings").value = id;
      await recording(`${DATA}${id}/`);
    } else await recording(DATA);
  } catch (e) {
    $("#metrics").textContent = e.message;
  }
  await poll();
  setInterval(poll, 2000);
})();
