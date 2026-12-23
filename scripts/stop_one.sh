#!/usr/bin/env bash
# usage: stop_one.sh <script-name-without-.py>   (stops one background job)
pkill -f "scripts/$1.py" 2>/dev/null
sleep 1
echo "remaining $1: $(pgrep -f "scripts/$1.py" | wc -l)"
