#!/bin/bash
# Play the bag through DISO, evaluate the trajectory, and compare with Table II of the paper.
# Environment: BAG, OUT, RATE (playback rate), START (s), SEQS (start/end of sequences 1 and 2, s), PORT (ROS master)
set -e
BAG=${BAG:-/data/aracati2017_diso.bag}
OUT=${OUT:-/out}
RATE=${RATE:-0.8}
START=${START:-60}
SEQS=${SEQS:-60 877 877 1755}
# DISO rewrites its trajectory files in this hard-coded folder while it runs.
EVAL_DIR=/home/da/project/ros/direct_sonar_ws/src/direct_sonar_odometry/evaluation
export ROS_MASTER_URI=http://localhost:${PORT:-11311}
export ROS_LOG_DIR=${ROS_LOG_DIR:-$(mktemp -d)}

[ -f "$BAG" ] || { echo "[demo] $BAG not found: run fetch_data.py first (see docker/Dockerfile.demo)"; exit 2; }
mkdir -p "$OUT"
source /ws/devel/setup.bash
echo "[demo] playing $BAG from ${START} s at rate ${RATE}"
roslaunch -p "${PORT:-11311}" /opt/demo/diso_headless.launch bag:="$BAG" rate:="$RATE" start:="$START" > "$OUT/ros.log" 2>&1 || true
cp "$EVAL_DIR"/*.txt "$OUT/"
# shellcheck disable=SC2086
python3 /opt/demo/evaluate.py "$BAG" "$OUT" $SEQS | tee "$OUT/eval.log"
python3 /opt/demo/check.py "$BAG" "$OUT" "$START" | tee -a "$OUT/eval.log"
