#!/bin/sh
# usage: sh tools/ds_build_bench.sh <label>
# Builds the current tree (fast profile), stages the built-in mods, and copies the exe and
# sunrise-native-mods into run/ds-bench/bin-<label>/ for tools/ds_bench.py --exe.
# Never run this while a bench is running: compiling skews the bench's timings.
set -e
cd "$(git rev-parse --show-toplevel)"
label=$1
mkdir -p run/ds-bench
echo "=== build $label $(date +%T)"
cargo build --profile fast -p sunrise-official > run/ds-bench/build-$label.log 2>&1 || { echo "BUILD FAILED $label"; tail -30 run/ds-bench/build-$label.log; exit 1; }
cargo run -q -p xtask -- stage-builtins client target/fast >> run/ds-bench/build-$label.log 2>&1 || { echo "STAGE FAILED $label"; exit 1; }
rm -rf run/ds-bench/bin-$label; mkdir -p run/ds-bench/bin-$label
cp target/fast/sunrise-official.exe run/ds-bench/bin-$label/
cp -r target/fast/sunrise-native-mods run/ds-bench/bin-$label/
echo "=== built $label $(date +%T)"
