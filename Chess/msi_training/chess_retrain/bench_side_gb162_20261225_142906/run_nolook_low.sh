#!/bin/bash
cd "$(dirname "$0")"
PY=../.venv/bin/python
echo "START nolookahead-low $(date -u +%FT%TZ)"
date +%s > nolook_low_start_epoch
nice -n 10 $PY match_nolookahead.py --elo 1320 --games 12 --workers 2 --offset 0 --tag _nolook_low
nice -n 10 $PY match_nolookahead.py --elo 1500 --games 12 --workers 2 --offset 4 --tag _nolook_low
nice -n 10 $PY match_nolookahead.py --elo 1700 --games 10 --workers 2 --offset 10 --tag _nolook_low
date +%s > nolook_low_end_epoch
echo "END nolookahead-low $(date -u +%FT%TZ)"
