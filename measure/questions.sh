#!/bin/sh
# Record every question the decision of whole-number sums is asked while kernels take their normal form, and class them.
#
#     measure/questions.sh OUT_DIR PYTHON [JOBS]
#
# Builds the extension with the record (`EMMY_QUESTIONS_DUMP`), runs the form, settle and answer tests, lowers every
# traced program of the RTX 5090's golden, JOBS at once and the memos emptied after each (eleven of them for
# ten minutes at most, the rest for two), lowers the ten again without the record, and writes OUT_DIR/report.txt
# (`questions.py`).
# With `RECORD_ONLY=1` the last two steps are left out.
set -e
out=$1 python=$2 jobs=${3:-3}
cd "$(dirname "$0")/.."
mkdir -p "$out"
rm -f "$out"/tests-* "$out"/real-* "$out"/lowered.*
case $(uname) in
  Darwin) flags="-C link-arg=-undefined -C link-arg=dynamic_lookup" built=dylib suffix=cpython-312-darwin.so ;;
  *) flags="" built=so suffix=cpython-312-x86_64-linux-gnu.so ;;
esac
PYO3_PYTHON=$python cargo rustc --release --locked -j "$jobs" -p emmy-ir-py -- $flags
rm -f emmy/emmy_ir.$suffix
cp target/release/libemmy_ir.$built emmy/emmy_ir.$suffix
rustc -O --edition 2024 --crate-type cdylib -o measure/liblevels.so measure/levels.rs
export PYTHONPATH=. EMMY_WORKERS=1 CUDA_VISIBLE_DEVICES=
for name in forms settles answers; do
  EMMY_QUESTIONS_DUMP="$out/tests-$name" "$python" -m pytest "tests/compiler/forms/test_$name.py" -q -p no:cacheprovider \
    -p no:randomly -p no:xdist -p measure.questions_plugin > "$out/$name.log" 2>&1 || true
  tail -n 1 "$out/$name.log"
done
golden=emmy/compiler/pipeline/search/golden/records/rtx5090_sm120.json
list() { "$python" -c "import json, sys; from measure.questions import HANDFUL as ten; n = len(json.load(open('$golden'))['programs']); $1"; }
EMMY_QUESTIONS_DUMP="$out/real" "$python" measure/questions_lower.py $golden "$out" with "$jobs" $(list "print(*ten, 127)")
EMMY_QUESTIONS_WHOLE=120 EMMY_QUESTIONS_DUMP="$out/real" "$python" measure/questions_lower.py $golden "$out" with "$jobs" \
  $(list "print(*(i for i in range(n) if str(i) not in {*ten, '127'}))")
[ -n "$RECORD_ONLY" ] || "$python" measure/questions_lower.py $golden "$out" without "$jobs" $(list "print(*ten)")
[ -n "$RECORD_ONLY" ] || "$python" measure/questions.py "$out" --json "$out/questions.json" > "$out/report.txt"
