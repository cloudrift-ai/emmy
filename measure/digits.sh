#!/bin/sh
# Put the digits of each coordinate in its place and class what is left, on the records `questions.sh` left in OUT_DIR.
#
#     measure/digits.sh OUT_DIR PYTHON [JOBS]
#
# Has the solver write every table it is asked (`EMMY_SOLVER_DUMP`), in the form, settle and answer tests and while the
# programs OUT_DIR/lowered.with says were lowered are lowered again, and writes OUT_DIR/digits.txt (`digits.py`).
set -e
out=$1 python=$2 jobs=${3:-3}
cd "$(dirname "$0")/.."
rm -f "$out"/tables-* "$out"/lowered.tables*
case $(uname) in
  Darwin) flags="-C link-arg=-undefined -C link-arg=dynamic_lookup" built=dylib suffix=cpython-312-darwin.so ;;
  *) flags="" built=so suffix=cpython-312-x86_64-linux-gnu.so ;;
esac
PYO3_PYTHON=$python cargo rustc --release --locked -j "$jobs" -p emmy-ir-py -- $flags
rm -f emmy/emmy_ir.$suffix
cp target/release/libemmy_ir.$built emmy/emmy_ir.$suffix
export PYTHONPATH=. EMMY_WORKERS=1 CUDA_VISIBLE_DEVICES=
for name in forms settles answers; do
  EMMY_SOLVER_DUMP="$out/tables-tests" "$python" -m pytest "tests/compiler/forms/test_$name.py" -q -p no:cacheprovider \
    -p no:randomly -p no:xdist > "$out/tables-$name.log" 2>&1 || true
  tail -n 1 "$out/tables-$name.log"
done
golden=emmy/compiler/pipeline/search/golden/records/rtx5090_sm120.json
lowered=$("$python" -c "
import json
held = {json.loads(line)['program'] for line in open('$out/lowered.with') if '\"seconds\"' in line}
print(*sorted(held - {127, 128}))")
EMMY_SOLVER_DUMP="$out/tables-real" "$python" measure/questions_lower.py $golden "$out" tables "$jobs" $lowered
EMMY_SOLVER_DUMP="$out/tables-slow" "$python" measure/questions_lower.py $golden "$out" tables-slow 2 127 128
"$python" measure/digits.py "$out" > "$out/digits.txt"
