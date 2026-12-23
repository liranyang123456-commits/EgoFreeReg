#!/usr/bin/env bash
# Stop every background benchmark / export / real-data job started from this project directory.
for pat in run_benchmark_suite export_qualitative run_real_world_validation run_deformation_sweep check_mesh_density; do
  pkill -f "scripts/${pat}.py" 2>/dev/null
done
sleep 2
echo "remaining: $(pgrep -f 'scripts/(run_benchmark_suite|export_qualitative|run_real_world_validation|run_deformation_sweep).py' | wc -l)"
