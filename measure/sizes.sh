#!/bin/sh
# Hold the normal form, and the solver's answers under it, to every size below the bound of a range.
#
#     measure/sizes.sh OUT_DIR PYTHON [JOBS]
#
# Builds the extension with the dump, normalizes and runs every kernel of `sized.py` at every size (`values.py`) with the
# tables that read a following range written on the way, has the form, settle and answer tests write theirs, and takes
# each table and each decision again at every size (`decisions.py`, `sizes_formula.py`). Writes OUT_DIR/values.txt,
# OUT_DIR/decisions.txt and OUT_DIR/formula.txt.
set -e
out=$1 python=$2 jobs=${3:-4}
cd "$(dirname "$0")/.."
mkdir -p "$out"
rm -f "$out"/made.* "$out"/tests.*
case $(uname) in
  Darwin) flags="-C link-arg=-undefined -C link-arg=dynamic_lookup" built=target/release/libemmy_ir.dylib suffix=cpython-312-darwin.so ;;
  *) flags="" built=target/release/libemmy_ir.so suffix=cpython-312-x86_64-linux-gnu.so ;;
esac
PYO3_PYTHON=$python cargo rustc --release --locked -j "$jobs" -p emmy-ir-py -- $flags
rm -f emmy/emmy_ir.$suffix
cp $built emmy/emmy_ir.$suffix
export EMMY_SOLVER_DUMP_FOLLOWED=1 PYTHONPATH=.
for name in forms settles answers; do
  EMMY_SOLVER_DUMP="$out/tests" "$python" -m pytest "tests/compiler/forms/test_$name.py" -q -p no:cacheprovider \
    -p no:randomly -p no:xdist > "$out/$name.log" 2>&1 &
done
wait
tail -qn 1 "$out/forms.log" "$out/settles.log" "$out/answers.log"
EMMY_SOLVER_DUMP="$out/made" "$python" measure/values.py "$out/body.json" --jobs "$jobs" --levels body written
# Kernel fusion runs in processes that share nothing, so in few of them.
EMMY_SOLVER_DUMP="$out/made" "$python" measure/values.py "$out/kernels.json" --jobs 2 --levels kernels
cat "$out/body.json" "$out/kernels.json" > "$out/values.json"
"$python" measure/sizes_report.py "$out/values.json" > "$out/values.txt"
"$python" measure/decisions.py "$out" --jobs "$jobs" --json "$out/decisions.json" > "$out/decisions.txt"
"$python" measure/sizes_formula.py "$out/decisions.json" > "$out/formula.txt"
