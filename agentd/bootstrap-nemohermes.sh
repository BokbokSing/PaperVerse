#!/bin/sh
set -eu

NEMOHERMES="node /home/node/.nemoclaw/source/bin/nemohermes.js"
SANDBOX="${LOWPOLY_NEMOHERMES_SANDBOX:-hermes-agentd}"
MODEL="${LOWPOLY_NEMOHERMES_MODEL:-nvidia/Qwen3.6-35B-A3B-NVFP4}"
PROJECT_ROOT="${LOWPOLY_PROJECT_ROOT:-/workspace/low-poly}"
READY_FILE=/tmp/nemohermes-bootstrap-ready
rm -f "$READY_FILE"

wait_http() {
    url="$1"
    label="$2"
    attempts="${3:-180}"
    i=0
    # OpenShell intentionally answers 404 at its root while the HTTP server is
    # healthy, so readiness here is transport reachability rather than 2xx.
    until curl -sS "$url" >/dev/null 2>&1; do
        i=$((i + 1))
        if [ "$i" -ge "$attempts" ]; then
            echo "[bootstrap] timed out waiting for $label: $url" >&2
            return 1
        fi
        sleep 2
    done
}

wait_http http://127.0.0.1:8000/v1/models "local vLLM"
wait_http http://127.0.0.1:8080/ "OpenShell gateway"

if ! $NEMOHERMES list --json 2>/dev/null \
    | node -e '
        let raw="";
        process.stdin.on("data", chunk => raw += chunk);
        process.stdin.on("end", () => {
          const name = process.argv[1];
          const parsed = JSON.parse(raw);
          const rows = Array.isArray(parsed) ? parsed : (parsed.sandboxes || []);
          const found = Array.isArray(rows)
            ? rows.some(row => row && row.name === name)
            : Object.prototype.hasOwnProperty.call(rows, name);
          process.exit(found ? 0 : 1);
        });
      ' "$SANDBOX"
then
    echo "[bootstrap] creating NemoHermes sandbox: $SANDBOX"
    NEMOCLAW_PROVIDER=vllm \
    NEMOCLAW_MODEL="$MODEL" \
    NEMOCLAW_SANDBOX_NAME="$SANDBOX" \
    NEMOCLAW_SANDBOX_GPU=0 \
    NEMOCLAW_ACCEPT_THIRD_PARTY_SOFTWARE=1 \
    NEMOCLAW_YES=1 \
    $NEMOHERMES onboard --fresh --non-interactive --yes \
        --agent hermes --name "$SANDBOX" --no-gpu \
        --yes-i-accept-third-party-software
fi

if /usr/local/bin/openshell policy get --global >/dev/null 2>&1; then
    echo "[bootstrap] OpenShell global policy is active; skipping sandbox policy update"
else
    $NEMOHERMES "$SANDBOX" policy-add \
        --from-file /home/node/.agentd/sandbox/agentd-mcp-policy.yaml --yes
fi

container_id=$(docker ps -aq \
    --filter "label=openshell.ai/sandbox-name=$SANDBOX" | head -n 1)
if [ -z "$container_id" ]; then
    echo "[bootstrap] OpenShell sandbox container not found: $SANDBOX" >&2
    exit 1
fi

if [ "$(docker inspect -f '{{.State.Running}}' "$container_id")" != true ]; then
    docker start "$container_id" >/dev/null
fi

wait_hermes_gateway() {
    i=0
    until docker top "$container_id" -eo pid,args 2>/dev/null \
        | grep -q '/usr/local/bin/hermes.real gateway run'; do
        i=$((i + 1))
        if [ "$i" -ge 90 ]; then
            docker logs --tail 100 "$container_id" >&2 || true
            echo "[bootstrap] Hermes gateway did not become ready" >&2
            return 1
        fi
        sleep 2
    done
}

# A persisted sandbox starts asynchronously after the OpenShell gateway.  Wait
# before docker exec/cp or uploads so a cold Compose start cannot race SSH and
# the Hermes gateway bootstrap.
wait_hermes_gateway

docker cp /home/node/.agentd/configure-hermes-agentd.py \
    "$container_id":/tmp/configure-hermes-agentd.py
config_state=$(docker exec --user 0 "$container_id" \
    /opt/hermes/.venv/bin/python /tmp/configure-hermes-agentd.py)

if [ "$config_state" = changed ]; then
    config_hash=$(docker exec "$container_id" sha256sum \
        /sandbox/.hermes/config.yaml | cut -d' ' -f1)
    env_hash=$(docker exec "$container_id" sha256sum \
        /sandbox/.hermes/.env | cut -d' ' -f1)
    mcp_hash=$(docker exec "$container_id" \
        /opt/hermes/.venv/bin/python -I \
        /usr/local/lib/nemoclaw/build-hermes-mcp-digest.py \
        --guard /usr/local/lib/nemoclaw/hermes-runtime-config-guard.py \
        --config /sandbox/.hermes/config.yaml)

    test "${#config_hash}" -eq 64
    test "${#env_hash}" -eq 64
    test "${#mcp_hash}" -eq 64

    docker exec --user 0 \
        -e CONFIG_HASH="$config_hash" \
        -e ENV_HASH="$env_hash" \
        -e MCP_HASH="$mcp_hash" \
        "$container_id" sh -eu -c '
          tmp=$(mktemp)
          trap "rm -f $tmp" EXIT
          printf "%s  /sandbox/.hermes/config.yaml\n%s  /sandbox/.hermes/.env\n# nemoclaw-hermes-mcp-state-v1 intended=%s applied=%s\n" \
            "$CONFIG_HASH" "$ENV_HASH" "$MCP_HASH" "$MCP_HASH" > "$tmp"
          install -o sandbox -g sandbox -m 640 "$tmp" /sandbox/.hermes/.config-hash
          install -o root -g root -m 444 "$tmp" /etc/nemoclaw/hermes.config-hash
        '
    docker restart "$container_id" >/dev/null
    wait_hermes_gateway
fi

$NEMOHERMES "$SANDBOX" upload \
    "$PROJECT_ROOT/agent/scripts/nemohermes_mcp_stdio_proxy.py" \
    /sandbox/nemohermes_mcp_stdio_proxy.py
$NEMOHERMES "$SANDBOX" upload \
    "$PROJECT_ROOT/agent/scripts/run_nemohermes_until_terminal.py" \
    /sandbox/run_nemohermes_until_terminal.py

$NEMOHERMES "$SANDBOX" exec --timeout 30 -- \
    /opt/hermes/.venv/bin/python /sandbox/nemohermes_mcp_stdio_proxy.py \
    agentd --list >/dev/null

touch "$READY_FILE"
echo "[bootstrap] NemoHermes is ready: $SANDBOX -> $MODEL -> AgentD MCP"
