#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
g++ -std=c++20 -O2 tests/core.cpp -o "$tmp/core"
"$tmp/core"
g++ -std=c++20 -O2 -DDQ9_EXPERIMENTAL_FREE_CHASE tests/core.cpp -o "$tmp/free_chase"
"$tmp/free_chase"
g++ -std=c++20 -O2 tests/history.cpp -o "$tmp/history"
"$tmp/history"
g++ -std=c++20 -O2 tests/micro_slide.cpp -o "$tmp/micro_slide_test"
"$tmp/micro_slide_test"
g++ -std=c++20 -O2 tests/snapshot.cpp -o "$tmp/snapshot_test"
"$tmp/snapshot_test"
g++ -std=c++20 -O2 tests/persistent_slide.cpp -o "$tmp/persistent_test"
"$tmp/persistent_test" "$tmp/persistent"
python tests/persistent_view.py "$tmp/persistent"
python tests/position_y_dag.py
python tests/node_y_view.py
python tests/player_domains.py
python tests/rta_birth_relation.py
python tests/rom_attempts.py
g++ -std=c++20 -O2 tests/attempt_points.cpp -o "$tmp/attempt_points"
python tests/attempt_points.py "$tmp/attempt_points"
python tests/pose_region_view.py
python tests/reverse_query.py --rank
python tests/boundary.py
python tests/feedback.py
python tests/no_feedback.py
for x in field frontier inverse rules engine micro_slide persistent_slide geometry_y position_y_dag pose_region; do g++ -std=c++20 -O2 "src/$x.cpp" -o "$tmp/$x"; done
if [[ $# -gt 0 ]]; then python tests/integration.py "$1"; fi
