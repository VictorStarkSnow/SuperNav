#!/usr/bin/env bash
# Switch the Go2 dock's navigation service between dry run and walking (run on the dock, as the user unitree).
#
#   nav_mode.sh dry      the resident dry-run service (supernav-go2-nav, starts at boot; never sends a command)
#   nav_mode.sh walk     watchdog + the service with --allow-walk, as transient units (gone after a reboot,
#                        which brings back the dry run). Extra flags go to the service: nav_mode.sh walk --allow-stairs
#   nav_mode.sh status   which one runs, the watchdog, the last lines of the logs
#
# Both use port 8792 and the same DDS: never both at once. Walking still needs ARM on the page.
set -euo pipefail

SN="$HOME/supernav-go2/SuperNav"
SERVICE_ARGS=(--iface eth10 --host 0.0.0.0 --port 8792 --log-dir "$HOME/supernav-go2/web-logs"
              --depth-url http://127.0.0.1:8090 --default-site site_1027_stair_office)
ENV_CMD="source $HOME/supernav-go2/env.sh && cd $SN && exec"

stop_unit() {   # stop a (transient) unit and wait until it is gone, so that its name can be used again
    systemctl --user stop "$1" 2>/dev/null || true
    for _ in $(seq 30); do systemctl --user is-active -q "$1" || break; sleep 1; done
    systemctl --user reset-failed "$1" 2>/dev/null || true
}

port_free() {  # a service started by hand (not by this script) would keep 8792 and the new one dies at once
    local pid
    pid=$(ss -ltnpH "sport = :8792" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2 || true)
    if [ -n "$pid" ]; then
        echo "8792 端口被进程 $pid 占着（不是 systemd 单元，可能是手动启动的）：" >&2
        tr '\0' ' ' < "/proc/$pid/cmdline" >&2; echo >&2
        echo "确认它可以停之后：kill -INT $pid，再重新运行本脚本" >&2
        return 1
    fi
}

wait_up() {
    for _ in $(seq 60); do
        curl -s -o /dev/null --max-time 2 http://127.0.0.1:8792/api/go2real/state && return 0
        sleep 1
    done
    echo "服务 60 秒内没有起来，看日志：$1" >&2
    return 1
}

case "${1:-status}" in
    dry)
        stop_unit supernav-go2-walk
        stop_unit supernav-go2-watchdog
        port_free
        systemctl --user start supernav-go2-nav
        wait_up "$HOME/supernav-go2/service.log"
        echo "演练模式（supernav-go2-nav）：不发任何指令"
        ;;
    walk)
        shift
        stop_unit supernav-go2-nav
        stop_unit supernav-go2-walk
        stop_unit supernav-go2-watchdog
        port_free
        systemd-run --user --unit=supernav-go2-watchdog --property=Restart=no --setenv=PYTHONUNBUFFERED=1 \
            /bin/bash -c "$ENV_CMD python scripts/local/go2_watchdog.py --iface eth10 >> $HOME/supernav-go2/watchdog.log 2>&1" >/dev/null
        sleep 3
        systemctl --user is-active -q supernav-go2-watchdog || { echo "看门狗没起来，不启动行走服务" >&2; exit 1; }
        systemd-run --user --unit=supernav-go2-walk --property=Restart=no --setenv=PYTHONUNBUFFERED=1 \
            /bin/bash -c "$ENV_CMD python scripts/local/go2_multifloor_service.py ${SERVICE_ARGS[*]} --allow-walk $* >> $HOME/supernav-go2/walk.log 2>&1" >/dev/null
        wait_up "$HOME/supernav-go2/walk.log"
        echo "可行走模式（supernav-go2-walk + 看门狗）：仍需在网页上 ARM。附加参数：${*:-无}"
        ;;
    status)
        for u in supernav-go2-nav supernav-go2-walk supernav-go2-watchdog; do
            printf '%-24s %s\n' "$u" "$(systemctl --user is-active "$u" 2>/dev/null || true)"
        done
        curl -s --max-time 3 http://127.0.0.1:8792/api/go2real/state | python3 -c '
import json, sys
d = json.load(sys.stdin); s = d["service"]
print("walk", s["walk"], "stairs", s["allow_stairs"], "down", s["allow_down"], "site", s["site"],
      "| located", d["located"], "armed", d["armed"], "mode", d["mode"])' 2>/dev/null || echo "8792 没有响应"
        ;;
    *)
        echo "用法：$0 dry | walk [服务参数...] | status" >&2
        exit 2
        ;;
esac
