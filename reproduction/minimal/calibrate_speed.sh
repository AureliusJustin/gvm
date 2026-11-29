#!/bin/bash
# Calibrate the BurstGPT replay speed: run vLLM alone (exclusive-lc) over the
# full trace window (DURATION = 600 s x 200 / speed) and report how loaded it is.
#   bash calibrate_speed.sh 150
# Target (the authors' A100 Exclusive run): ~8.8% of requests with TTFT > 1 s,
# median ~103 ms, P99 ~5 s. Results go to ~/calib/s<speed>/; the newest run is
# also left in ~/gvm/data/overall/vllm+diffusion as the Exclusive result.
set -uo pipefail
S=${1:?speed}
DUR=$(( 120000 / S ))
DATA=$HOME/gvm/data/overall/vllm+diffusion
mkdir -p "$HOME/calib/s$S" "$HOME/calib/old"
mv "$DATA"/vllm-exclusive-lc-*.json "$HOME/calib/old/" 2>/dev/null
echo "=== speed $S, duration $DUR s"
OUT=$HOME/calib/s$S METHODS=exclusive-lc GVM_TIME_SCALE=$S DURATION=$DUR \
	bash "$(dirname "$0")/run_fig11a.sh" > "$HOME/calib/s$S/run.log" 2>&1
f=$(ls -t "$DATA"/vllm-exclusive-lc-*.json 2>/dev/null | head -1)
[ -n "$f" ] || { echo "no result; see ~/calib/s$S/run.log"; exit 1; }
cp "$f" "$HOME/calib/s$S/"
python3 - "$f" "$S" <<'PY'
import json, sys
j = json.load(open(sys.argv[1])); t = [x for x in j["ttfts"] if x > 0]
s = j.get("scheduled_s") or []
ordered = all(a <= b for a, b in zip(s, s[1:])) if s else False
over = sum(1 for x in t if x > 1.0) / len(t) * 100
print(f"speed {sys.argv[2]}: completed {j['completed']}  TTFT >1 s: {over:.1f}%  "
      f"median {j['median_ttft_ms']:.0f} ms  P99 {j['p99_ttft_ms']:.0f} ms  "
      f"median ITL {j['median_itl_ms']:.1f} ms  arrival-ordered={ordered}")
PY
