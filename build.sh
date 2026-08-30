#!/usr/bin/env bash
# Build the sandbox image and run the sanity checks we defined.
# Run this from repo root: ./build.sh
#
# This could NOT be executed in the environment these files were authored
# in (no Docker there) — treat every step as unverified until it passes here.

set -e

IMAGE="paper2code-sandbox:latest"
DOCKERFILE="sandbox.Dockerfile"
touch sandbox-requirements.txt # for the first run, where there is no sandbox-requirements.txt file

echo "== Building $IMAGE from $DOCKERFILE =="
docker build -t "$IMAGE" -f "$DOCKERFILE" .


# Checks
echo
echo "== Check 1: non-root user =="
WHOAMI=$(docker run --rm --user 1000:1000 "$IMAGE" whoami)
if [ "$WHOAMI" = "sandbox" ]; then
  echo "PASS: running as '$WHOAMI'"
else
  echo "FAIL: expected 'sandbox', got '$WHOAMI'"
  exit 1
fi

echo
echo "== Check 3: bind mount + workdir behave as file_ops.py expects =="
TMPDIR=$(mktemp -d)
echo "hello from host" > "$TMPDIR/a.txt"
OUTPUT=$(docker run --rm --user 1000:1000 \
  -v "$TMPDIR:/workspace" -w /workspace "$IMAGE" cat a.txt)
rm -rf "$TMPDIR"
if [ "$OUTPUT" = "hello from host" ]; then
  echo "PASS: bind mount readable inside container as expected"
else
  echo "FAIL: expected 'hello from host', got '$OUTPUT'"
  exit 1
fi

echo
echo "== Check 4: --network none actually blocks network =="
if docker run --rm --network none "$IMAGE" \
  python -c "import socket; socket.create_connection(('8.8.8.8', 53), timeout=3)" 2>/dev/null; then
  echo "FAIL: network call succeeded — --network none is not blocking as expected"
  exit 1
else
  echo "PASS: network call correctly blocked"
fi

echo
echo "== Check 5: write permission inside /workspace as non-root =="
TMPDIR=$(mktemp -d)
docker run --rm --user 1000:1000 -v "$TMPDIR:/workspace" -w /workspace "$IMAGE" \
  bash -c "echo written > out.txt"
if [ -f "$TMPDIR/out.txt" ]; then
  echo "PASS: sandbox user can write into the bind-mounted workspace"
else
  echo "FAIL: write did not land on host — check chown in $DOCKERFILE"
  exit 1
fi
rm -rf "$TMPDIR"

echo
echo "All checks passed."