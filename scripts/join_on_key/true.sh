cd /private/tmp/claude-501/s/080588337561/scratchpad/tip5
for p in 0 1 2 3; do EMMY_GOLDEN_FILE= PYTHONPATH=$PWD FOR=95 timeout 115 nice /Users/dikobraz/Projects/emmy/venv/bin/python -W ignore true.py ${D:-tr}/true.$p.jsonl $p 4 > ${D:-tr}/log.$p 2>&1 & done; wait; wc -l ${D:-tr}/true.*.jsonl | tail -1; tail -qn1 ${D:-tr}/log.*
