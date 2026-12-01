#!/bin/bash
# Push train-a -> train-b -> train-c (full) sequentially; each waits for the previous kernel to COMPLETE.
cd "$(dirname "$0")"
for s in a b c; do
  echo "$(date '+%F %T') push train-$s"
  kaggle kernels push -p build/train-$s --accelerator NvidiaTeslaT4 || exit 1
  sleep 180   # let Kaggle register the new version before polling
  while :; do
    st=$(kaggle kernels status elzaff/kp-uafaimm-train-$s 2>&1)
    case "$st" in
      *COMPLETE*) echo "$(date '+%F %T') train-$s COMPLETE"; break ;;
      *ERROR*|*CANCEL*) echo "$(date '+%F %T') train-$s FAILED: $st"; exit 1 ;;
    esac
    sleep 600
  done
done
echo "$(date '+%F %T') all stages done"
