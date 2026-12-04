#!/bin/bash
cd ~/probe
echo "### ncu full (first kernel only)"
ncu --launch-count 1 --section SpeedOfLight ./probe 2>&1 | grep -v -E "^(name|cc|runtime|SMs|max|warp|regs|shared|L2|global|smClock|theor|copy|empty|last)" | head -40
echo "### nsys"
nsys profile -o $HOME/probe/probe_nsys --force-overwrite true --stats=true ./probe 2>&1 | tail -40
ls -la $HOME/probe/
