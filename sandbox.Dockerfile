# Shared sandbox image for all three execution tools: bash (Manager),
# run_code (Coder), run_tests (Tester). One image, one build — the trust
# boundary between roles is enforced by which tools are bound to which
# LangGraph node (bash is Manager-only), not by separate images.
#
# Build:
#   docker build -t paper2code-sandbox:latest -f docker/Dockerfile docker/
#
# Rebuild only needed when sandbox-requirements.txt changes — the pip
# install layer is cached otherwise, so container startup stays fast
# without needing a long-lived container (each run_code/run_tests/bash
# call still uses a fresh --rm container; see file_ops.py).

FROM python:3.11-slim

# System deps needed to build some Python packages from source (e.g. if a
# wheel isn't available for this platform). Kept minimal on purpose —
# no git, no network tools beyond what pip itself needs at build time.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Non-root user, matching --user 1000:1000 passed by file_ops.py's bash()
# (and intended for run_code/run_tests too) — generated code should never
# run as root inside the container, even though --network none and the
# bind-mount scope already limit what damage it could do.
RUN groupadd -g 1000 sandbox && \
    useradd -u 1000 -g 1000 -m -s /bin/bash sandbox

# Dependencies baked in at build time, not at run time. This layer is
# cached by Docker and only re-runs when sandbox-requirements.txt actually
# changes — this is what keeps per-call container startup fast, instead of
# reinstalling torch/numpy on every bash/run_code/run_tests call.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
COPY sandbox-requirements.txt /tmp/sandbox-requirements.txt
RUN uv pip install --system --no-cache --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/sandbox-requirements.txt

# /workspace is where file_ops.py bind-mounts root_dir (-v {root_dir}:/workspace).
# Created here so it exists with the right ownership before any container
# runs; the bind mount will overlay it, but the directory + permissions
# need to already be correct for the non-root user to write into it.
RUN mkdir -p /workspace && chown sandbox:sandbox /workspace
WORKDIR /workspace

USER sandbox

# No CMD/ENTRYPOINT — file_ops.py's bash()/run_code()/run_tests() all pass
# the exact command to run explicitly (`docker run ... image timeout N bash -c "..."`),
# so there's nothing meaningful to default to here.