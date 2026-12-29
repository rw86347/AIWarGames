#!/bin/bash
cd "$(dirname "$0")"
PY=../.venv/bin/python
echo "START nolookahead $(date -u +%FT%TZ)"
date +%s > nolook_start_epoch
nice -n 10 $PY match_nolookahead.py --elo 2000 --games 12 --workers 2 --offset 0 --tag _nolook
nice -n 10 $PY match_nolookahead.py --elo 2200 --games 12 --workers 2 --offset 4 --tag _nolook
nice -n 10 $PY match_nolookahead.py --elo 2400 --games 10 --workers 2 --offset 10 --tag _nolook
date +%s > nolook_end_epoch
echo "END nolookahead $(date -u +%FT%TZ)"
