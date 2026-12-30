#!/bin/bash
# rerun.sh CHECKOUT GOLDEN FOLDER [report]: rerun.py in the interpreter of $PY.
exec nice "${PY:-python3}" -W ignore "$(dirname "$0")/rerun.py" "$@"
