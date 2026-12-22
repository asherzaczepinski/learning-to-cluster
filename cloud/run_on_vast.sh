#!/bin/bash
# Rent one GPU on Vast.ai, run cloud/experiments.sh, bring the results home, delete the box.
#
#   bash cloud/run_on_vast.sh            # DRY RUN: shows the cheapest matching GPU and the cost. Rents nothing.
#   bash cloud/run_on_vast.sh --go       # actually rents it (spends Vast credit)
#
# Safety: price cap, hard time limit, the box is deleted when this script exits
# (verified), and the box deletes itself after the time limit even if this Mac
# goes to sleep (same pattern as the Race Hawks render boxes).
set -u
# Run from a private copy: bash reads scripts from disk as it goes, so editing this file while a job
# is running used to scramble the running launcher (Dec 18: it deleted a box without pulling the model).
if [ -z "${LTC_LAUNCHER_COPY:-}" ]; then
  tmp=$(mktemp -t ltc_launcher); cp "$0" "$tmp"
  LTC_LAUNCHER_COPY=1 LTC_HERE="${LTC_HERE:-$(cd "$(dirname "$0")/.." && pwd)}" exec bash "$tmp" "$@"
fi
MAX_DPH=${MAX_DPH:-0.50}      # $/hour cap
MAX_HOURS=${MAX_HOURS:-2}     # hard limit
EXP=${EXP:-cloud/experiments.sh}   # which experiment script to run on the box
EXTRA_RSYNC=${EXTRA_RSYNC:-}       # extra rsync filter rules, applied first (e.g. skip data a job doesn't need)
DETACH=${DETACH:-0}   # 1 = start the job and exit; the Mac can turn off. Bring results home later with cloud/collect.sh
PULL=${PULL:-"clusterability/runs/*.pt clusterability/results/runs.*"}   # what to bring home
MIN_TFLOPS=${MIN_TFLOPS:-60}  # GPU speed floor (RTX 4090 is about 80; 3090 about 35; 4060 Ti about 22)
MIN_CORES=${MIN_CORES:-16}
MAX_DOWN_TB=${MAX_DOWN_TB:-10}   # $ per TB downloaded (Dec 22: a $0.37/hr box charged $50/TB; test 9 paid ~$1.7 in bandwidth)
DISK=${DISK:-30}   # GB (Dec 21: 30 filled up with Hugging Face caches during test-8 prep)    # CPU cores floor (puzzle generation runs on the CPU)
GO=0; [ "${1:-}" = "--go" ] && GO=1
HERE="${LTC_HERE:-$(cd "$(dirname "$0")/.." && pwd)}"
# safety: never upload or touch anything unless HERE really is the project folder
[ -f "$HERE/cloud/run_on_vast.sh" ] && [ -d "$HERE/proto" ] || { echo "refusing to run: project folder not found (HERE=$HERE)"; exit 1; }
K=$(tr -d '\n ' < "$HOME/.config/vastai/vast_api_key")
LOG="$HERE/cloud/vast-run.log"
el(){ echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
vast(){ curl -s --retry 3 --max-time 40 -H "Authorization: Bearer $K" "$@"; }

AVOID=""; [ -f "$HERE/cloud/avoid_machines.txt" ] && for m in $(cat "$HERE/cloud/avoid_machines.txt"); do AVOID="$AVOID\"machine_id\":{\"neq\":$m},"; done
Q='{"rentable":{"eq":true},"rented":{"eq":false},"num_gpus":{"eq":1},"verified":{"eq":true},"gpu_ram":{"gte":16000},"total_flops":{"gte":'"$MIN_TFLOPS"'},"cpu_cores_effective":{"gte":'"$MIN_CORES"'},"inet_down":{"gte":200},"reliability2":{"gte":0.97},"disk_space":{"gte":'"$DISK"'},"dph_total":{"lte":'"$MAX_DPH"'},"inet_down_cost":{"lte":'"$(python3 -c "print($MAX_DOWN_TB/1024)")"'},'"$AVOID"'"cuda_max_good":{"gte":12.4},"type":"on-demand","order":[["dph_total","asc"]],"limit":40}'
export AVOID_IPS="$HERE/cloud/avoid_ips.txt"
read -r OID GPU PRICE CORES LOC < <(vast -G "https://console.vast.ai/api/v0/bundles/" --data-urlencode "q=$Q" | python3 -c "
import json,sys
import os
NEAR={'US','CA','MX','GB','IE','FR','DE','NL','BE','LU','CH','AT','IT','ES','PT','DK','SE','NO','FI','IS','PL','CZ','SK','HU','SI','HR','RO','BG','EE','LV','LT','GR'}
bad=set(open(os.environ['AVOID_IPS']).read().split()) if os.path.exists(os.environ.get('AVOID_IPS','')) else set()
offers=[x for x in json.load(sys.stdin)['offers'] if (x.get('public_ipaddr') or '').strip() not in bad and (x.get('geolocation') or '').split(',')[-1].strip() in NEAR]  # North America + Europe only: uploads to Asia crawled (Dec 19)
o=offers[0]
print(o['id'], o['gpu_name'].replace(' ','_'), round(o['dph_total'],3), int(o.get('cpu_cores_effective',0)), (o.get('geolocation') or '?').replace(' ','_'))")
[ -z "${OID:-}" ] && { el "no offer under \$$MAX_DPH/hr right now"; exit 1; }
CREDIT=$(vast "https://console.vast.ai/api/v0/users/current/" | python3 -c "import json,sys; print(round(float(json.load(sys.stdin).get('credit',0)),2))")
el "cheapest match: $GPU, $CORES CPU cores, \$$PRICE/hr, $LOC (offer $OID). Credit \$$CREDIT."
el "expected run (75 min estimate) => about \$$(python3 -c "print(round($PRICE*1.25,2))"); hard cap $MAX_HOURS h => at most \$$(python3 -c "print(round($PRICE*$MAX_HOURS,2))")"
[ $GO = 1 ] || { el "dry run only. Re-run with --go to rent it."; exit 0; }

IID=""
cleanup(){ [ -n "$IID" ] || return; for i in 1 2 3 4 5 6; do vast -X DELETE "https://console.vast.ai/api/v0/instances/$IID/" >/dev/null; sleep 5
  left=$(vast "https://console.vast.ai/api/v1/instances/" | python3 -c "import json,sys
try: print(sum(1 for x in json.load(sys.stdin).get('instances',[]) if str(x.get('id'))=='$IID'))
except Exception: print('?')"); [ "$left" = "0" ] && { el "instance $IID deleted (verified gone)"; IID=""; return; }; done
  el "!! instance $IID may still be running - delete it at https://cloud.vast.ai/instances/"; }
trap cleanup EXIT INT TERM

IID=$(vast -X PUT -H 'Content-Type: application/json' "https://console.vast.ai/api/v0/asks/$OID/" -d '{"client_id":"me","image":"pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime","disk":'"${DISK:-30}"',"runtype":"ssh_direct ssh_proxy"}' | python3 -c "import json,sys; print(json.load(sys.stdin).get('new_contract',''))")
[ -z "$IID" ] && { el "rent failed"; exit 1; }
el "rented instance $IID"
for i in $(seq 1 90); do read -r ST h p < <(vast "https://console.vast.ai/api/v0/instances/$IID/" | python3 -c "
import json,sys
d=json.load(sys.stdin); d=d.get('instances',d)
print(d.get('actual_status') or '?', d.get('public_ipaddr') or d.get('ssh_host') or '?', (d.get('ports') or {}).get('22/tcp',[{}])[0].get('HostPort') or d.get('ssh_port') or '?')")
  [ "$ST" = "running" ] && [ "$h" != "?" ] && [ "$p" != "?" ] && break; sleep 10; done
[ "$ST" = "running" ] || { el "box never came up ($ST)"; exit 1; }
h=$(echo "$h" | tr -d ' ')
SSH(){ ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o StrictHostKeyChecking=accept-new -i "$HOME/.ssh/id_ed25519" -p "$p" "root@$h" "$@"; }
# Dec 21: some hosts block their direct port (box 67173934) -> after ~3 min try Vast's SSH proxy; neither -> give up
# (the cleanup trap deletes the box) instead of billing a box nothing can reach.
SSH_OK=0
for i in $(seq 1 9); do SSH true 2>/dev/null && { SSH_OK=1; break; }; sleep 10; done
if [ $SSH_OK = 0 ]; then
  read -r h2 p2 < <(vast "https://console.vast.ai/api/v0/instances/$IID/" | python3 -c "
import json,sys
d=json.load(sys.stdin); d=d.get('instances',d)
print(d.get('ssh_host') or '?', d.get('ssh_port') or '?')")
  el "direct ssh ($h:$p) not answering; trying the proxy $h2:$p2"
  h=$h2; p=$p2
  for i in $(seq 1 9); do SSH true 2>/dev/null && { SSH_OK=1; break; }; sleep 10; done
fi
[ $SSH_OK = 1 ] || { el "!! box unreachable (direct and proxy); deleting it"; exit 1; }
el "ssh ok ($h:$p)"
# self-delete after the time limit, even if this Mac disconnects
if [ "$DETACH" = 1 ]; then
  # detached: when the job finishes (or after MAX_HOURS), STOP the box (disk kept, GPU billing stops); collect.sh later
  cat > "$HERE/cloud/.finish_stop.tmp" <<FS
#!/bin/bash
start=\$(date +%s)
while [ ! -f /root/DONE2 ] && [ \$(( \$(date +%s) - start )) -lt $((MAX_HOURS*3600)) ]; do sleep 30; done
sleep ${STOP_GRACE:-120}
# keep asking until the box is really stopped (Dec 21: two boxes billed idle for hours after a single request)
for t in \$(seq 1 30); do
  echo "\$(date) try \$t" >> /root/stop_result.txt
  curl -s -X PUT -H "Authorization: Bearer $K" -H 'Content-Type: application/json' https://console.vast.ai/api/v0/instances/$IID/ -d '{"state":"stopped"}' >> /root/stop_result.txt 2>&1
  sleep 120
done
FS
  scp -q -o StrictHostKeyChecking=accept-new -P "$p" -i "$HOME/.ssh/id_ed25519" "$HERE/cloud/.finish_stop.tmp" "root@$h:/root/finish_stop.sh"; rm -f "$HERE/cloud/.finish_stop.tmp"
  SSH "setsid nohup bash /root/finish_stop.sh > /dev/null 2>&1 < /dev/null &" || true
  el "detached: box will STOP itself when done (or after $MAX_HOURS h); collect with cloud/collect.sh"
else
SSH "nohup bash -c 'sleep $((MAX_HOURS*3600)); curl -s -X DELETE -H \"Authorization: Bearer $K\" https://console.vast.ai/api/v0/instances/$IID/' >/dev/null 2>&1 &" || true
fi
SSH "export DEBIAN_FRONTEND=noninteractive; (command -v rsync >/dev/null || (apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq rsync >/dev/null 2>&1)); command -v rsync" | tee -a "$LOG"
COPIED=0
for try in 1 2 3; do
  rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p $p -i $HOME/.ssh/id_ed25519" \
  ${EXTRA_RSYNC:-} --exclude .venv --include 'realpool/' --include 'realpool/cache/***' --exclude '*.npz' --exclude site --exclude 'router' --exclude '__pycache__' --exclude 'results/*.png' --exclude 'runs' --exclude '.git' --exclude 'baselines' --exclude 'paper' --exclude 'ckpt_real.pt' --exclude 'ckpt_conv.pt' --exclude 'ckpt_conv2.pt' --exclude 'ckpt_ctx.pt' --exclude 'ckpt2.pt' --exclude 'ckpt_hd.pt' \
  "$HERE/" "root@$h:/root/ltc/" && { el "code copied"; COPIED=1; break; }
  el "upload attempt $try failed; retrying"; sleep 15
done
[ $COPIED = 1 ] || { el "!! code copy failed; deleting the box"; exit 1; }
SSH "pip install -q scikit-learn scipy diptest matplotlib 2>&1 | tail -1; nvidia-smi --query-gpu=name --format=csv,noheader; nproc"
SSH "cd /root/ltc && setsid nohup bash $EXP > /root/exp.log 2>&1 < /dev/null &"
el "experiments started; polling"
if [ "$DETACH" = 1 ]; then
  el "DETACHED: box $IID keeps running; results wait on the box until 'bash cloud/collect.sh' (it self-deletes after $MAX_HOURS h)"
  IID=""   # disarm the cleanup trap: the box stays up for collect.sh
  exit 0
fi
DEADLINE=$(( $(date +%s) + MAX_HOURS*3600 - 300 ))
while [ "$(date +%s)" -lt $DEADLINE ]; do
  SSH "test -f /root/DONE2 || (test -f /root/DONE && ! test -f /root/retry.sh)" 2>/dev/null && break
  SSH "tail -1 /root/exp.log" 2>/dev/null | sed 's/^/   remote: /' | tee -a "$LOG"; sleep 60
done
# Pull every file with retries and VERIFY it (sha256 must match the box) before anything gets deleted.
ALL_OK=1
set -f   # Dec 21: without this, a PULL glob like picker/results/* expanded to the MAC's files (old cv.json) and the pull "failed"
for pat in $PULL; do
  mkdir -p "$HERE/$(dirname "$pat")"
  ok=0
  for try in 1 2 3 4 5; do
    rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p $p -i $HOME/.ssh/id_ed25519" "root@$h:/root/ltc/$pat" "$HERE/$(dirname "$pat")/" 2>/dev/null || { sleep 10; continue; }
    remote=$(SSH "cd /root/ltc && sha256sum $pat 2>/dev/null" | awk '{print $1}' | sort | tr '\n' ' ')
    local=$(cd "$HERE" && for f in $(SSH "cd /root/ltc && ls $pat 2>/dev/null"); do shasum -a 256 "$f" | awk '{print $1}'; done | sort | tr '\n' ' ')
    [ -n "$remote" ] && [ "$remote" = "$local" ] && { ok=1; break; }
    sleep 10
  done
  [ $ok = 1 ] && el "pulled + verified $pat" || { el "!! FAILED to pull/verify $pat"; ALL_OK=0; }
done
set +f
if [ $ALL_OK != 1 ]; then
  el "!! not deleting the box so the files can be recovered (it self-deletes at the time limit)"
  IID=""   # disarm the cleanup trap
fi
scp -q -P "$p" -i "$HOME/.ssh/id_ed25519" "root@$h:/root/exp.log" "$HERE/cloud/exp.log" 2>/dev/null
el "results pulled"
