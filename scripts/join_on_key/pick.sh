n=$1; shift; D=/private/tmp/claude-501/s/080588337561/scratchpad/tip3; mkdir -p $D/q/$n; rm -f $D/q/$n/autotune.db*; cd $D
Q2_GPU="NVIDIA GeForce RTX 5090" NEW=${NEW:-/private/tmp/claude-501/s/080588337561/scratchpad/w/rec/full_free.json} PICKDB=$D/q/$n/autotune.db EMMY_GOLDEN_FILE= EMMY_WORKERS=4 PYTHONPATH=$D exec /Users/dikobraz/Projects/emmy/venv/bin/python -W ignore pick.py "$@"
