#!/bin/bash
# Budget guard for a Vast.ai instance. Run it on the Mac for as long as the
# instance exists (caffeinate keeps the Mac awake):
#   START_CREDIT=9.13 caffeinate -i bash reproduction/minimal/vast_guard.sh <instance_id> [cap_usd]
#
# Every 2 minutes it estimates the total spent since START_CREDIT (the larger of
# the credit drop and hours x price + downloads). It destroys the instance, after
# copying back whatever results exist, when either
#   - the estimate gets within 15 minutes of spending (+ $0.15) of the cap, or
#   - run_fig11a.sh has finished (summary.txt says "finished"), so idle disk time
#     isn't billed. Set DESTROY_WHEN_DONE=0 to keep the instance after the runs.
# Destroying ends all billing (a stopped Vast instance still pays for its disk).
set -uo pipefail

V=${VASTAI:-$HOME/.venvs/vastai/bin/vastai}
ID=${1:?usage: START_CREDIT=<credit before renting> vast_guard.sh <instance_id> [cap_usd]}
CAP=${2:-8.50}
START_CREDIT=${START_CREDIT:?set START_CREDIT to the credit balance before renting}
KEY=${SSH_KEY:-$HOME/.ssh/vastai}
OUT=${OUT:-$(cd "$(dirname "$0")/../.." && pwd)/results}
DOWNLOAD_GB=${DOWNLOAD_GB:-60}   # setup downloads ~55 GB
mkdir -p "$OUT"
log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$OUT/vast_guard.log"; }

field() {  # field <json> <key>; unwraps {"instances": {...}} as returned by show instance
	python3 -c '
import json, sys
d = json.loads(sys.argv[1] or "{}")
if isinstance(d, dict) and "instances" in d:
    d = d["instances"] or {}
if isinstance(d, list):
    d = d[0] if d else {}
v = d.get(sys.argv[2]) if isinstance(d, dict) else None
print("" if v is None else v)' "$1" "$2" 2>/dev/null
}

ssh_target() {  # prints "user host port" for the instance
	"$V" ssh-url "$ID" 2>/dev/null | sed -nE 's#^ssh://([^@]+)@([^:]+):([0-9]+).*#\1 \2 \3#p' | head -1
}

fetch_results() {  # copy back the packed results, or pack whatever exists
	local t u h p
	t=$(ssh_target); [ -n "$t" ] || { log "fetch: no ssh address"; return 1; }
	read -r u h p <<<"$t"
	local o=(-i "$KEY" -p "$p" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o BatchMode=yes)
	timeout 300 ssh "${o[@]}" "$u@$h" 'cd ~ && { [ -f fig11a_results.tgz ] && grep -q finished fig11a_results/summary.txt 2>/dev/null \
		|| tar -czf fig11a_results.tgz fig11a_results gvm/data/overall setup.log xsched-build.log tgs-build.log 2>/dev/null; true; }'
	local dst="$OUT/fig11a_results_$(date +%Y%m%d-%H%M%S).tgz"
	timeout 600 scp -i "$KEY" -P "$p" -o StrictHostKeyChecking=accept-new -o BatchMode=yes "$u@$h:~/fig11a_results.tgz" "$dst" \
		&& log "results copied to $dst" || { log "fetch: scp failed"; return 1; }
}

destroy() {
	log "destroying instance $ID ($1)"
	fetch_results || log "WARNING: could not copy results before destroying"
	for _ in 1 2 3; do
		"$V" destroy instance "$ID" -y >/dev/null 2>&1
		sleep 10
		[ -n "$(field "$("$V" show instance "$ID" --raw 2>/dev/null)" id)" ] || { log "instance $ID destroyed; billing stopped"; exit 0; }
	done
	log "ERROR: instance $ID still exists. Destroy it now on vast.ai or with: $V destroy instance $ID"
	exit 1
}

log "guarding instance $ID: cap \$$CAP of spend since credit \$$START_CREDIT"
warned=0
while true; do
	inst=$("$V" show instance "$ID" --raw 2>/dev/null)
	if [ -z "$(field "$inst" id)" ]; then
		# The API sometimes returns nothing for a live instance. Only give up after
		# 6 checks over ~3 minutes in which neither "show instance" nor the
		# instance list knows the id; otherwise keep guarding.
		gone=1
		for try in 1 2 3 4 5 6; do
			sleep 30
			inst=$("$V" show instance "$ID" --raw 2>/dev/null)
			listed=$("$V" show instances --raw 2>/dev/null | python3 -c "import json,sys; print(any(str(i.get('id'))=='$ID' for i in json.load(sys.stdin)))" 2>/dev/null)
			if [ -n "$(field "$inst" id)" ] || [ "$listed" = True ]; then gone=0; break; fi
		done
		if [ "$gone" = 1 ]; then log "instance $ID does not exist (or is gone); exiting"; exit 0; fi
		[ -n "$(field "$inst" id)" ] || { log "API returned no data for $ID but it is listed; retrying next round"; sleep 60; continue; }
	fi
	dph=$(field "$inst" dph_total); started=$(field "$inst" start_date); down=$(field "$inst" inet_down_cost)
	credit=$(field "$("$V" show user --raw 2>/dev/null)" credit)
	read -r spent est_c est_t margin < <(python3 - "$START_CREDIT" "${credit:-$START_CREDIT}" "${dph:-0}" "${started:-0}" "${down:-0}" "$DOWNLOAD_GB" <<'EOF'
import sys, time
start, credit, dph, started, down, gb = map(float, sys.argv[1:])
est_c = start - credit
hours = max(0.0, time.time() - started) / 3600 if started else 0.0
est_t = hours * dph + down * gb
print(f"{max(est_c, est_t):.3f} {est_c:.3f} {est_t:.3f} {dph * 0.25 + 0.15:.3f}")
EOF
)
	status=$(field "$inst" actual_status)
	log "status=$status  spent≈\$$spent (credit drop \$$est_c, time-based \$$est_t)  price \$$dph/h"
	if python3 -c "import sys; sys.exit(0 if $spent + $margin >= $CAP else 1)"; then
		destroy "spend \$$spent is within \$$margin of the \$$CAP cap"
	fi
	if [ "$warned" = 0 ] && python3 -c "import sys; sys.exit(0 if $spent >= 0.8 * $CAP else 1)"; then
		log "WARNING: 80% of the cap used"; warned=1
	fi
	if [ "${DESTROY_WHEN_DONE:-1}" = 1 ] && [ "$status" = running ]; then
		t=$(ssh_target)
		if [ -n "$t" ]; then
			read -r u h p <<<"$t"
			if timeout 30 ssh -i "$KEY" -p "$p" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o BatchMode=yes \
				"$u@$h" 'grep -q "=== finished" ~/fig11a_results/summary.txt 2>/dev/null'; then
				destroy "run_fig11a.sh finished"
			fi
		fi
	fi
	sleep 120
done
