#!/usr/bin/env bash
set -e
set -o pipefail
cd "$(dirname "$0")"
arguments=("$@")
result_folder=proof
for ((index = 0; index < ${#arguments[@]}; ++index)); do
  if [[ "${arguments[index]}" == "--output" ]] &&
     ((index + 1 < ${#arguments[@]})); then
    result_folder="${arguments[index + 1]}"
  fi
done
mkdir -p "$result_folder"
make
./bin/scan_integrity --input data --output proof --benchmark "${arguments[@]}" \
  2>&1 | tee "$result_folder/run.log"
