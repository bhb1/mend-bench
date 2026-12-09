#!/bin/bash
# End any agent whose log has not grown for 10 minutes, in every running container of a Harbor job.
# usage: stall_watch.sh <job_name> <container-name-pattern (grep -E)>
JOB="$1"; PAT="$2"
RESCUE="$(cd "$(dirname "$0")/.." && pwd)/jobs/rescued"
S="${TMPDIR:-/tmp}/mendcad_stall_$JOB"; mkdir -p "$S"
until docker ps --format '{{.Names}}' | grep -Eq "$PAT"; do sleep 10; pgrep -f "job-name $JOB" >/dev/null || exit 0; done
while pgrep -f "job-name $JOB" >/dev/null; do
  for C in $(docker ps --format '{{.Names}}' | grep -E "$PAT"); do
    # progress = log lines other than API retry notices (a hung request keeps writing those)
    sz=$(docker exec "$C" sh -c 'cat /logs/agent/*.txt /logs/agent/*.log 2>/dev/null | grep -vc api_retry' 2>/dev/null)
    [ -z "$sz" ] && continue
    last=$(cat "$S/$C.size" 2>/dev/null); idle=$(cat "$S/$C.idle" 2>/dev/null || echo 0)
    if [ "$sz" = "$last" ]; then idle=$((idle + 30)); else idle=0; echo "$sz" > "$S/$C.size"; fi
    if [ "$idle" -ge 600 ]; then
      echo "$(date +%H:%M:%S) $C: no agent output for 10 min; ending the agent. RERUN THIS TRIAL"
      mkdir -p "$RESCUE/$C" && docker cp "$C:/app/output/." "$RESCUE/$C/" >/dev/null 2>&1
      docker exec "$C" sh -c 'pkill -f claude' 2>/dev/null
      idle=0
    fi
    echo "$idle" > "$S/$C.idle"
  done
  sleep 30
done
echo "job finished"
