#!/bin/bash
cd "$(dirname "$0")"
PY=../.venv/bin/python
echo "START lookahead $(date -u +%FT%TZ)"
date +%s > look_start_epoch
nice -n 10 $PY match.py --elo 2000 --games 12 --movetime 500 --workers 2 --offset 0 --tag _look
nice -n 10 $PY match.py --elo 2200 --games 12 --movetime 500 --workers 2 --offset 4 --tag _look
nice -n 10 $PY match.py --elo 2400 --games 10 --movetime 500 --workers 2 --offset 10 --tag _look
date +%s > look_end_epoch
echo "END lookahead $(date -u +%FT%TZ)"
