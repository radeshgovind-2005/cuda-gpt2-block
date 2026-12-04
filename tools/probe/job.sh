#!/bin/bash
cd ~/probe
echo "### host: $(hostname)  date: $(date -Is)"
echo "### OS"; cat /etc/os-release | head -2; uname -r
echo "### CPU"; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Socket|NUMA node\(s\)"; free -g | head -2
echo "### nvidia-smi"; nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max,clocks.max.sm,clocks.max.mem,power.limit --format=csv
nvidia-smi topo -m 2>/dev/null | head -5
echo "### tools"; which nvcc nsys ncu nvprof cmake gcc g++; nvcc --version | tail -2; nsys --version 2>&1; ncu --version 2>&1 | tail -1; gcc --version | head -1; cmake --version | head -1
echo "### build"; nvcc -O3 -arch=sm_89 probe.cu -o probe 2>&1 && ./probe
echo "### nvprof test"; nvprof ./probe 2>&1 | head -15
echo "### ncu test"; ncu --kernel-name copyk --launch-count 1 --metrics gpu__time_duration.sum,dram__bytes.sum ./probe 2>&1 | tail -15
echo "### nsys test"; nsys profile -o probe_nsys --force-overwrite true ./probe > /dev/null 2>&1; echo "nsys exit=$?"; ls -la probe_nsys* 2>&1
