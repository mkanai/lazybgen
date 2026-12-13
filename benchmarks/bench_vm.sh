#!/bin/bash
# Release benchmark on a temporary GCE VM: create it, build two refs, run ab_run.sh,
# copy the results back, delete the VM. Run it locally from the repo root; it blocks
# for the whole run (about 3 hours on n2-highmem-16), so start it in tmux or screen.
#
#   benchmarks/bench_vm.sh --project PROJECT --zone ZONE --fixtures gs://BUCKET/PREFIX \
#       --base v0.4.0 --new my-branch [options]
#
# Required:
#   --project P          GCP project to create the VM in
#   --zone Z             zone, ideally the fixture bucket's region (same-region reads)
#   --fixtures URI       gs:// prefix holding the fixtures and MANIFEST.md5; also the
#                        remote-read target (BUCKET in ab_run.sh)
#   --base REF           ref measured as "base" (usually the last release tag)
#   --new REF            ref measured as "new"
# Options:
#   --account A          gcloud account for every gcloud call (default: the active one)
#   --service-account S  VM service account; it needs read access to --fixtures
#   --tags T             network tags, e.g. one whose firewall rule allows ssh
#   --machine-type M     default n2-highmem-16 (the published tables use it)
#   --name N             VM name, default lazybgen-bench-<date>
#   --out DIR            results directory, default bench-results-<date>
#   --keep               leave the VM running afterwards
#   --setup-only         stop after building both refs, and keep the VM (for one-off runs)
#
# Nothing project-specific is stored here; pass it on the command line. The two refs
# are shipped as a git bundle, so unpushed commits work. ssh goes through the host
# alias that `gcloud compute config-ssh` writes (NAME.ZONE.PROJECT).
# Summarize afterwards with: python benchmarks/summarize_ab.py DIR
set -euo pipefail

usage() { sed -n '2,26p' "$0" >&2; exit 2; }
PROJECT='' ZONE='' FIXTURES='' BASE='' NEW='' ACCOUNT='' SA='' TAGS='' KEEP=0 SETUP_ONLY=0
MACHINE=n2-highmem-16
STAMP=$(date +%Y%m%d)
NAME=lazybgen-bench-$STAMP
OUT=bench-results-$STAMP
while [ $# -gt 0 ]; do
    case $1 in
        --project) PROJECT=$2; shift 2 ;;
        --zone) ZONE=$2; shift 2 ;;
        --fixtures) FIXTURES=${2%/}; shift 2 ;;
        --base) BASE=$2; shift 2 ;;
        --new) NEW=$2; shift 2 ;;
        --account) ACCOUNT=$2; shift 2 ;;
        --service-account) SA=$2; shift 2 ;;
        --tags) TAGS=$2; shift 2 ;;
        --machine-type) MACHINE=$2; shift 2 ;;
        --name) NAME=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --keep) KEEP=1; shift ;;
        --setup-only) SETUP_ONLY=1; KEEP=1; shift ;;
        -h|--help) usage ;;
        *) echo "unknown option: $1" >&2; usage ;;
    esac
done
for v in PROJECT ZONE FIXTURES BASE NEW; do
    [ -n "${!v}" ] || { echo "missing --$(echo $v | tr A-Z a-z)" >&2; usage; }
done
cd "$(git rev-parse --show-toplevel)"
git rev-parse -q --verify "$BASE^{commit}" >/dev/null || { echo "unknown ref: $BASE" >&2; exit 1; }
git rev-parse -q --verify "$NEW^{commit}" >/dev/null || { echo "unknown ref: $NEW" >&2; exit 1; }

gc() { if [ -n "$ACCOUNT" ]; then gcloud --account "$ACCOUNT" --project "$PROJECT" "$@"; else gcloud --project "$PROJECT" "$@"; fi; }
HOST=$NAME.$ZONE.$PROJECT
SSH=(ssh -n -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 "$HOST")
log() { echo "[$(date +%H:%M:%S)] $*"; }

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
# Bundle both refs under branch names unique to this run, so the VM can check
# them out whatever they are called. Created without -f, so an existing branch
# of that name is never moved, and only the branches made here are deleted.
REF_BASE=bench-vm-$$-base
REF_NEW=bench-vm-$$-new
git branch "$REF_BASE" "$BASE" >/dev/null
git branch "$REF_NEW" "$NEW" >/dev/null || { git branch -D "$REF_BASE" >/dev/null; exit 1; }
bundled=0
git bundle create -q "$TMP/lzb.bundle" "$REF_BASE" "$REF_NEW" && bundled=1
git branch -D "$REF_BASE" "$REF_NEW" >/dev/null
[ "$bundled" = 1 ] || exit 1
log "base $(git rev-parse --short "$BASE") ($BASE), new $(git rev-parse --short "$NEW") ($NEW)"

create=(compute instances create "$NAME" --zone "$ZONE" --machine-type "$MACHINE"
        --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud
        --boot-disk-size 200GB --boot-disk-type pd-balanced --scopes cloud-platform
        --labels purpose=lazybgen-bench)
[ -n "$SA" ] && create+=(--service-account "$SA")
[ -n "$TAGS" ] && create+=(--tags "$TAGS")
log "creating $NAME ($MACHINE)"
gc "${create[@]}" --format="value(name,status)"
cleanup_vm() {
    if [ "$KEEP" = 1 ]; then log "kept $NAME; delete it with: gcloud --project $PROJECT compute instances delete $NAME --zone $ZONE"
    else log "deleting $NAME"; gc compute instances delete "$NAME" --zone "$ZONE" --quiet; fi
}
trap 'cleanup_vm; rm -rf "$TMP"' EXIT
gc compute config-ssh >/dev/null
for _ in $(seq 1 20); do "${SSH[@]}" true 2>/dev/null && break; sleep 15; done

log "installing toolchain"
"${SSH[@]}" 'set -e
sudo NEEDRESTART_SUSPEND=1 DEBIAN_FRONTEND=noninteractive apt-get update -qq
sudo NEEDRESTART_SUSPEND=1 DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential git libsqlite3-dev python3-dev bc ca-certificates gnupg curl >/dev/null
# The image ships gcloud as a snap, which is unreliable here; use the apt package.
curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" | sudo tee /etc/apt/sources.list.d/google-cloud-sdk.list >/dev/null
sudo apt-get update -qq && sudo NEEDRESTART_SUSPEND=1 DEBIAN_FRONTEND=noninteractive apt-get install -y -qq google-cloud-cli >/dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
lscpu | grep "Model name"'

log "building both refs and fetching fixtures"
scp -q -o BatchMode=yes "$TMP/lzb.bundle" benchmarks/vm_setup.sh benchmarks/ab_run.sh benchmarks/build_ab.py "$HOST:"
"${SSH[@]}" "PATH=/usr/bin:\$PATH bash ~/vm_setup.sh ~/lzb.bundle $REF_BASE $REF_NEW '$FIXTURES'"

if [ "$SETUP_ONLY" = 1 ]; then
    log "set up; builds in $HOST:bench/base and bench/new, fixtures in bench/test_data"
    exit 0
fi

log "running ab_run.sh (about 3 hours)"
"${SSH[@]}" "cd ~/bench && cp ~/ab_run.sh . && (BUCKET='$FIXTURES' setsid nohup bash ./ab_run.sh > main.log 2>&1 < /dev/null &)"
# '[a]b_run.sh' so that pgrep cannot match the remote shell running this test,
# whose own command line holds the pattern.
until "${SSH[@]}" 'grep -q "^DONE" ~/bench/main.log || ! pgrep -f "[a]b_run.sh" >/dev/null' 2>/dev/null; do sleep 120; done
"${SSH[@]}" 'cat ~/bench/main.log'

mkdir -p "$OUT"
scp -q -r -o BatchMode=yes "$HOST:bench/results/*" "$OUT/"
"${SSH[@]}" 'cd ~/bench && cat main.log; for b in base new; do echo "$b $(git -C $b log --oneline -1)"; done; lscpu | grep "Model name"' > "$OUT/run_info.txt"
log "results in $OUT; summarize with: python benchmarks/summarize_ab.py $OUT"
grep -q "^DONE" "$OUT/run_info.txt" || { echo "ab_run.sh did not finish; see $OUT/run_info.txt" >&2; exit 1; }
# ab_run.sh goes on past a failed stage and still prints DONE; its "exit N" lines say which.
if grep -qE "^ +exit [1-9]" "$OUT/run_info.txt"; then
    echo "some stages failed (nonzero exit in $OUT/run_info.txt); their logs are in $OUT" >&2
    exit 1
fi
