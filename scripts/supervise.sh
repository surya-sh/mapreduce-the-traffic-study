#!/usr/bin/env bash
# Keep a cluster run going: run each stage of experiments.overnight, then rerun it while
# `missing` says something is unsaved (each stage skips what is saved, so a rerun resumes).
# Something on the shared master SIGKILLs our processes now and then; this loop is small
# and outlives them. If the loop itself is killed, start it again with the same arguments.
#
#   nohup setsid scripts/supervise.sh RUN_ID [overnight options...] > ~/supervise.log 2>&1 &
#
# Stages run in the order of $STAGES (default: demand calibrate mapreduce grid), each at
# most $ROUNDS times (default 4); a stage still missing work after that is logged and the
# run moves on: a month with no trips on HDFS can never finish its demand table.
set -uo pipefail
RUN_ID="${1:?usage: supervise.sh RUN_ID [overnight options...]}"
shift
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python3}"
ROUNDS="${ROUNDS:-4}"
STAGES="${STAGES:-demand calibrate mapreduce grid}"
# Smaller hadoop clients on the shared master; costs no cluster capacity.
export HADOOP_CLIENT_OPTS="${HADOOP_CLIENT_OPTS:--Xmx512m}"
say() { echo "$(date -u +%FT%TZ) supervise: $*"; }
say "run ${RUN_ID}, stages: ${STAGES}, options: $*"
for stage in ${STAGES}; do
  for round in $(seq 1 "${ROUNDS}"); do
    if "${PY}" -m experiments.overnight missing --of "${stage}" --run-id "${RUN_ID}" "$@"; then
      break
    fi
    say "${stage}: round ${round}"
    "${PY}" -m experiments.overnight "${stage}" --run-id "${RUN_ID}" "$@"
    say "${stage}: round ${round} exited $?"
    [ "${round}" -lt "${ROUNDS}" ] && sleep 60
  done
  "${PY}" -m experiments.overnight missing --of "${stage}" --run-id "${RUN_ID}" "$@" \
    && say "${stage}: complete" || say "${stage}: INCOMPLETE after ${ROUNDS} rounds, moving on"
done
say "done"
