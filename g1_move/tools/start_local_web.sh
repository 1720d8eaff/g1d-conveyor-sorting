#!/usr/bin/env bash
# Start the project's local pages independently of a terminal. No hardware mode.
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

if ! systemctl --user show-environment >/dev/null 2>&1; then
  echo '无法访问当前用户的服务管理器，请在已登录的桌面终端运行。' >&2
  exit 1
fi

start_page() {
  local name=$1 port=$2 command=$3 expected_title=$4 body
  local unit="g1-move-local-${name}"
  if systemctl --user is-active --quiet "${unit}.service"; then
    echo "已在运行：${unit}"
  elif body=$(curl --noproxy '*' --silent --fail --max-time 2 "http://127.0.0.1:${port}/"); then
    if [[ "$body" != *"<title>${expected_title}</title>"* ]]; then
      echo "端口 ${port} 返回了其他网页，不能确认 ${name} 就绪；保留现有进程，请检查端口占用。" >&2
      exit 1
    fi
    echo "端口 ${port} 已有对应的项目网页，保留现有进程。"
  else
    systemd-run --user --collect --unit="$unit" \
      --description="G1 Move local ${name}" \
      --property="WorkingDirectory=$project_root" \
      --property=Restart=on-failure --property=RestartSec=3 \
      "$project_root/g1-move" "$command" --port "$port"
  fi
  local ready=false
  for attempt in {1..40}; do
    if body=$(curl --noproxy '*' --silent --fail --max-time 1 "http://127.0.0.1:${port}/"); then
      if [[ "$body" != *"<title>${expected_title}</title>"* ]]; then
        echo "端口 ${port} 返回了其他网页，不能确认 ${name} 就绪；请检查该服务的日志与端口占用。" >&2
        exit 1
      fi
      ready=true
      break
    fi
    sleep 0.25
  done
  if [[ "$ready" != true ]]; then
    echo "页面 ${port} 尚未就绪。查看日志：journalctl --user -u ${unit} -n 40 --no-pager" >&2
    exit 1
  fi
  echo "可访问：http://127.0.0.1:${port}/"
}

start_page deploy 8772 deploy 'G1-D · 部署与实验向导'
start_page planning 8765 view 'G1 Move · 上半身工作台'
start_page simulation 8767 control 'G1 Move · 实时模型控制台'
echo '精度工作台：http://127.0.0.1:8765/precision'
echo '关闭终端不会关闭这些页面；重启电脑后重新运行本脚本。真机控制页面需现场单独启动。'
