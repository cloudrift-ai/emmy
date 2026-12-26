#!/bin/sh
# Measure the rule that cuts cells into boxes against the solver, on every table the form tests ask it.
#
#     measure/run.sh OUT_DIR [PYTHON]
#
# Builds the extension with the dump (macOS), runs the form tests with `EMMY_SOLVER_DUMP` set, lists the cells of each
# distinct table, cuts them, compares, checks the fast cut against the brute force and writes OUT_DIR/report.txt.
# `python measure/report.py OUT_DIR/out.json --case NAME` prints the tables a case asked.
set -e
out=$1 python=${2:-/Users/dikobraz/Projects/emmy/venv/bin/python}
cd "$(dirname "$0")/.."
mkdir -p "$out/dump"
rm -f "$out"/dump/forms.* "$out"/dump/settles.* "$out"/dump/answers.*
PYO3_PYTHON=$python cargo rustc --release --locked -p emmy-ir-py -- -C link-arg=-undefined -C link-arg=dynamic_lookup
rm -f emmy/emmy_ir.cpython-312-darwin.so
cp target/release/libemmy_ir.dylib emmy/emmy_ir.cpython-312-darwin.so
for name in forms settles answers; do
  EMMY_SOLVER_DUMP="$out/dump/$name" "$python" -m pytest "tests/compiler/forms/test_$name.py" -q -p no:cacheprovider \
    -p no:randomly -p no:xdist > "$out/$name.log" 2>&1 &
done
wait
tail -qn 1 "$out/forms.log" "$out/settles.log" "$out/answers.log"
PYTHONPATH=. "$python" measure/measure.py "$out/dump/" "$out/out.json"
"$python" measure/check.py "$out/out.json" --cells 24
"$python" measure/report.py "$out/out.json" > "$out/report.txt"
