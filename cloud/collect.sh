#!/bin/bash
# Bring home results from rented Vast boxes that finished while this Mac was off, then delete them.
#
#   bash cloud/collect.sh                 # every running instance
#   PULL="proto/ckpt_real.pt proto/realmix_log.txt" bash cloud/collect.sh
#
# For each instance: if /root/DONE2 exists, pull the PULL files (rsync with retries), verify each
# file's sha256 against the box, and only then delete the box (verified on the v1 list).
# A box that isn't done yet is left alone (it still self-deletes at its time limit).
set -u
# Run from a private copy: bash reads scripts from disk as it goes, so editing this file while a job
# is running used to scramble the running launcher (Dec 18: it deleted a box without pulling the model).
if [ -z "${LTC_COLLECT_COPY:-}" ]; then
  tmp=$(mktemp -t ltc_collect); cp "$0" "$tmp"
  LTC_COLLECT_COPY=1 LTC_HERE="${LTC_HERE:-$(cd "$(dirname "$0")/.." && pwd)}" exec bash "$tmp" "$@"
fi
HERE="${LTC_HERE:-$(cd "$(dirname "$0")/.." && pwd)}"
# safety: never upload or touch anything unless HERE really is the project folder
[ -f "$HERE/cloud/run_on_vast.sh" ] && [ -d "$HERE/proto" ] || { echo "refusing to run: project folder not found (HERE=$HERE)"; exit 1; }
PULL=${PULL:-"proto/ckpt_real.pt proto/realmix_log.txt"}
K=$(tr -d '\n ' < "$HOME/.config/vastai/vast_api_key")
LOG="$HERE/cloud/vast-run.log"
el(){ echo "[$(date '+%H:%M:%S')] collect: $*" | tee -a "$LOG"; }
vast(){ curl -s --retry 3 --max-time 40 -H "Authorization: Bearer $K" "$@"; }

vast "https://console.vast.ai/api/v1/instances/" | python3 -c "
import json,sys
for x in json.load(sys.stdin).get('instances',[]):
    p=(x.get('ports') or {}).get('22/tcp',[{}])[0].get('HostPort') or x.get('ssh_port')
    print(x['id'], x.get('public_ipaddr','').strip() or x.get('ssh_host'), p, x.get('actual_status'))" | while read -r IID h p ST; do
  if [ "$ST" != "running" ]; then  # a box that stopped itself after training: start it again to read its disk
    el "instance $IID is $ST; starting it to collect results"
    vast -X PUT -H 'Content-Type: application/json' "https://console.vast.ai/api/v0/instances/$IID/" -d '{"state":"running"}' >/dev/null
    for i in $(seq 1 80); do
      read -r ST h p < <(vast "https://console.vast.ai/api/v0/instances/$IID/" | python3 -c "
import json,sys
d=json.load(sys.stdin); d=d.get('instances',d)
print(d.get('actual_status') or '?', (d.get('public_ipaddr') or '?').strip(), (d.get('ports') or {}).get('22/tcp',[{}])[0].get('HostPort') or d.get('ssh_port') or '?')")
      [ "$ST" = "running" ] && ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new -i "$HOME/.ssh/id_ed25519" -p "$p" "root@$h" true 2>/dev/null && break
      sleep 15
    done
    [ "$ST" = "running" ] || { el "instance $IID could not be started yet (GPU busy?); try again later"; continue; }
  fi
  SSH(){ ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -i "$HOME/.ssh/id_ed25519" -p "$p" "root@$h" "$@" 2>/dev/null; }
  if ! SSH "test -f /root/DONE2"; then
    SSH true || { el "instance $IID: can't ssh to $h:$p yet; try again in a minute"; continue; }
    el "instance $IID ($ST) not finished yet; leaving it"; continue
  fi
  ok_all=1
  for pat in $PULL; do
    mkdir -p "$HERE/$(dirname "$pat")"; ok=0
    for try in 1 2 3 4 5; do
      rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p $p -i $HOME/.ssh/id_ed25519" "root@$h:/root/ltc/$pat" "$HERE/$(dirname "$pat")/" 2>/dev/null || { sleep 10; continue; }
      r=$(SSH "cd /root/ltc && sha256sum $pat" | awk '{print $1}' | sort | tr '\n' ' ')
      l=$(cd "$HERE" && for f in $(SSH "cd /root/ltc && ls $pat"); do shasum -a 256 "$f" | awk '{print $1}'; done | sort | tr '\n' ' ')
      [ -n "$r" ] && [ "$r" = "$l" ] && { ok=1; break; }
      sleep 10
    done
    [ $ok = 1 ] && el "instance $IID: pulled + verified $pat" || { el "instance $IID: !! could not verify $pat (box kept)"; ok_all=0; }
  done
  if [ $ok_all = 1 ]; then
    for i in 1 2 3 4 5 6; do
      vast -X DELETE "https://console.vast.ai/api/v0/instances/$IID/" >/dev/null; sleep 6
      left=$(vast "https://console.vast.ai/api/v1/instances/" | python3 -c "import json,sys; print(sum(1 for x in json.load(sys.stdin).get('instances',[]) if str(x.get('id'))=='$IID'))")
      [ "$left" = "0" ] && { el "instance $IID deleted (verified)"; break; }
    done
  fi
done
