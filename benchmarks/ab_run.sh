#!/bin/bash
# Release A/B of two lazybgen builds, the procedure behind the README tables.
# Expects ~/bench/base and ~/bench/new: two checkouts, each built in place in its
# own .venv with the harness deps and bgen==1.9.0, and ~/bench/test_data holding
# the fixtures (generate_test_bgen.py --mode ladder and --mode upscale, or a copy).
# BUCKET is the gs:// prefix the same fixtures were uploaded to.
# Measured on an n2-highmem-16 (16 vCPU, 125 GB); takes about 3 hours.
# The two builds alternate base, new, base, new so drift shows in the bgen package (the control).
#
#  1. compare_libraries.py, published settings (1 warmup, median of 3, --max-full-gb 64), 2 rounds.
#  2. compare_upscaled.py --suite all --max-output-gb 40 (needs ~125 GB RAM), 2 rounds. Both builds run
#     new's copy of the harness, so they time the same cases in the same order, and each round
#     shuffles that order with its own seed: a short case is sensitive to the allocator state
#     the cases before it leave, and a fixed order repeats the same state every round.
#  3. peak_memory.py, both builds.   4. readme_figures.py, both builds.
#  4b. summarize_ab.py --suspects-only lists the local cases slower on new in every round;
#     case_ab.py re-times each in fresh processes (case_ab.log), which decides whether it
#     is a regression or an artifact of running in one process.
#  5. compare_remote_builds.py base/new interleaved, 2 passes of 5 (order swapped).
#  6. whole-file download baseline: gcloud storage cp of the 500k x 10k file, 5 times.
cd ~/bench || exit 1
D=$HOME/bench/test_data
R=$HOME/bench/results; mkdir -p $R
BUCKET=${BUCKET:?set BUCKET to the gs:// prefix holding the fixtures}
echo "START $(date -Is)"
for round in 1 2; do
  for b in base new; do
    echo "== libs $b r$round $(date -Is)"
    (cd $b && .venv/bin/python benchmarks/compare_libraries.py --data-dir $D --output $R/libs_${b}_r${round}.json --max-full-gb 64) > $R/libs_${b}_r${round}.log 2>&1; echo "   exit $?"
  done
done
for round in 1 2; do
  for b in base new; do
    echo "== upscaled $b r$round $(date -Is)"
    (cd $b && .venv/bin/python $HOME/bench/new/benchmarks/compare_upscaled.py --data-dir $D --output $R/upscaled_${b}_r${round}.json --suite all --max-output-gb 40 --shuffle-seed $round) > $R/upscaled_${b}_r${round}.log 2>&1; echo "   exit $?"
  done
done
for b in base new; do
  echo "== peak_memory $b $(date -Is)"
  (cd $b && .venv/bin/python benchmarks/peak_memory.py --data-dir $D --output $R/peak_${b}.json) > $R/peak_${b}.log 2>&1; echo "   exit $?"
done
for b in base new; do
  echo "== readme_figures $b $(date -Is)"
  (cd $b && .venv/bin/python benchmarks/readme_figures.py --data-dir $D) > $R/figures_${b}.log 2>&1; echo "   exit $?"
done
echo "== suspects $(date -Is)"
new/.venv/bin/python new/benchmarks/summarize_ab.py $R --suspects-only > $R/suspects.txt || echo "   exit 1 (summarize_ab)"
mapfile -t SUSPECTS < $R/suspects.txt
if [ ${#SUSPECTS[@]} -gt 0 ]; then
  CASES=(); for s in "${SUSPECTS[@]}"; do CASES+=(--case "$s"); done
  printf '   %s\n' "${SUSPECTS[@]}"
  new/.venv/bin/python new/benchmarks/case_ab.py --data-dir $D "${CASES[@]}" --output $R/case_ab.json \
    base=$HOME/bench/base new=$HOME/bench/new > $R/case_ab.log 2>&1; echo "   exit $?"
else
  echo "   none"
fi
echo "== remote pass1 $(date -Is)"
new/.venv/bin/python new/benchmarks/compare_remote_builds.py --build base=$HOME/bench/base --build new=$HOME/bench/new --bucket $BUCKET --reps 5 --max-full-gb 64 --output $R/remote_p1.json > $R/remote_p1.log 2>&1; echo "   exit $?"
echo "== remote pass2 $(date -Is)"
new/.venv/bin/python new/benchmarks/compare_remote_builds.py --build new=$HOME/bench/new --build base=$HOME/bench/base --bucket $BUCKET --reps 5 --max-full-gb 64 --output $R/remote_p2.json > $R/remote_p2.log 2>&1; echo "   exit $?"
echo "== download baseline $(date -Is)"
rm -f $R/download.log  # this run's timings only
for i in 1 2 3 4 5; do
  rm -f /tmp/dl.bgen; t0=$(date +%s.%N); gcloud storage cp -q $BUCKET/test_500000s_10000v_zlib_8bit.bgen /tmp/dl.bgen 2>/dev/null; rc=$?; t1=$(date +%s.%N)
  # A timing only for a complete copy; a failed one shows as a nonzero exit, which bench_vm.sh checks.
  if [ $rc -eq 0 ] && [ -s /tmp/dl.bgen ]; then
    echo "download $i $(echo "$t1 - $t0" | bc) s $(stat -c %s /tmp/dl.bgen) bytes" | tee -a $R/download.log
  else
    echo "   exit ${rc/#0/1} (download $i)"
  fi
done
rm -f /tmp/dl.bgen
echo "DONE $(date -Is)"
