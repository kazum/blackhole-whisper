#!/bin/bash
# serve_unit.sh [--system]   prints a systemd unit file for the transcription server (tools/serve.sh run) to stdout.
#
#   User unit (default):
#     mkdir -p ~/.config/systemd/user
#     bash whisper/tools/serve_unit.sh > ~/.config/systemd/user/tt-whisper-asr.service
#     systemctl --user daemon-reload && systemctl --user enable --now tt-whisper-asr
#     loginctl enable-linger "$USER"        # (once, needs privileges) so that it starts at boot without a login
#   System unit (runs as the current user, ordered after docker.service):
#     bash whisper/tools/serve_unit.sh --system > tt-whisper-asr.service    # then install it as root
#
# The path of serve.sh is taken from this script's location at generation time: generate the unit again after
# moving the repository. Optional environment file (user unit: ~/.config/tt-whisper-asr/env, system unit:
# /etc/tt-whisper-asr.env; mode 600 when it holds a key), lines such as
#   TT_SERVE_OPTS=--host 0.0.0.0 --port 9000
#   ASR_API_KEY=...
#   TT_CONTAINER=ttw
set -e
SERVE=$(cd "$(dirname "$0")" && pwd)/serve.sh
mode=user
case "${1:-}" in
  "") ;;
  --system) mode=system;;
  *) echo "usage: $0 [--system]" >&2; exit 2;;
esac
if [ $mode = user ]; then
  envfile='-%h/.config/tt-whisper-asr/env'; wanted=default.target; unit_extra=""; svc_extra=""
else
  envfile='-/etc/tt-whisper-asr.env'; wanted=multi-user.target
  unit_extra=$'After=docker.service\nRequires=docker.service\n'
  svc_extra="User=$(id -un)"$'\n'
fi
cat <<EOF
[Unit]
Description=Whisper transcription server on a Tenstorrent Blackhole card (OpenAI-compatible HTTP API)
${unit_extra}StartLimitIntervalSec=600
StartLimitBurst=5

[Service]
Type=exec
${svc_extra}Environment=TT_SERVE_LOCK_WAIT=1800
EnvironmentFile=${envfile}
ExecStart=${SERVE} run \$TT_SERVE_OPTS
ExecStartPost=${SERVE} wait-ready \$TT_SERVE_OPTS
ExecStop=${SERVE} stop \$TT_SERVE_OPTS
KillMode=mixed
Restart=on-failure
RestartSec=20
RestartPreventExitStatus=75 78
TimeoutStartSec=2400
TimeoutStopSec=300

[Install]
WantedBy=${wanted}
EOF
