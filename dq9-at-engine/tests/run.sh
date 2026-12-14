#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m unittest discover -t . -s tests -p 'test_*.py' -v
for test in position_y_dag node_y_view player_domains rta_birth_relation rom_attempts pose_region_view boundary feedback; do
    python "tests/$test.py"
done
python tests/reverse_query.py --rank
