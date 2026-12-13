#!/bin/bash
# Prepare a bench VM for ab_run.sh: build two lazybgen refs side by side and fetch the fixtures.
#
#   vm_setup.sh BUNDLE BASE_REF NEW_REF FIXTURES
#
# BUNDLE    a git bundle holding both refs (bench_vm.sh copies it to ~/lzb.bundle)
# BASE_REF  ref built into ~/bench/base, e.g. v0.4.0 or master
# NEW_REF   ref built into ~/bench/new, e.g. a release branch
# FIXTURES  gs:// prefix holding the benchmark fixtures and their MANIFEST.md5
#
# Each build gets its own uv venv with the harness deps and bgen==1.9.0 (the
# comparison library) and is built in place. The fixtures are copied to
# ~/bench/test_data and checked against MANIFEST.md5. Needs git, a C/C++
# toolchain, uv and gcloud on PATH (bench_vm.sh installs them).
set -euo pipefail
if [ $# -ne 4 ]; then
    sed -n '2,15p' "$0" >&2
    exit 2
fi
BUNDLE=$1 BASE_REF=$2 NEW_REF=$3 FIXTURES=${4%/}
export PATH=$HOME/.local/bin:$PATH
mkdir -p ~/bench/test_data
cd ~/bench
(
    if ! gcloud storage cp -r "$FIXTURES/*" test_data/ > dl.log 2>&1; then
        echo "MD5 exit fetch-failed" >> dl.log
        exit 0
    fi
    cd test_data
    if md5sum -c --quiet MANIFEST.md5 > ../md5.log 2>&1; then rc=0; else rc=$?; fi
    echo "MD5 exit $rc" >> ../dl.log
) &
fetch=$!
for name in base new; do
    ref=$BASE_REF
    [ "$name" = new ] && ref=$NEW_REF
    rm -rf "$name"
    git clone -q --no-checkout "$BUNDLE" "$name"
    (
        cd "$name"
        git checkout -q "$ref"
        git submodule update -q --init --recursive
        uv venv -q -p 3.12 .venv
        uv pip install -q -p .venv/bin/python setuptools wheel cython numpy psutil
        uv pip install -q -p .venv/bin/python -e ".[dev]"
        uv pip install -q -p .venv/bin/python "bgen==1.9.0"
        .venv/bin/python setup.py build_ext --inplace > build.log 2>&1
        echo "$name: $(git log --oneline -1)"
        .venv/bin/python -c "import lazybgen; print('  ', lazybgen.__file__, lazybgen.get_build_info())"
    )
done
wait $fetch
tail -2 dl.log
if ! grep -q "MD5 exit 0" dl.log; then
    echo "fixture checksums failed:" >&2
    head -5 md5.log >&2
    exit 1
fi
echo SETUPDONE
