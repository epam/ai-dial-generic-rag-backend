FROM ghcr.io/astral-sh/uv:latest AS uv

FROM python:3.13-slim-trixie AS builder

WORKDIR /opt

RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/root/.cache/pypoetry \
    --mount=type=bind,source=./pyproject.toml,target=./pyproject.toml \
    --mount=type=bind,source=./poetry.lock,target=./poetry.lock \
    pip install poetry==2.1.3 && \
    poetry self add poetry-plugin-export && \
    poetry export -f requirements.txt --without-hashes --without dev > ./requirements.txt

FROM python:3.13-slim-trixie AS runner

WORKDIR /opt/app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    FASTMCP_LOG_ENABLED=false \
    DO_NOT_TRACK=true

RUN apt-get update && \
    apt-get install --no-install-recommends -y \
      libmagic1 && \
    apt-get satisfy -y \
      "util-linux (>=2.41.5-0+deb13u1)" \
      "openssl (>=3.5.10-1~deb13u1)" \
      "libssl3t64 (>=3.5.10-1~deb13u1)" \
      "openssl-provider-legacy (>=3.5.10-1~deb13u1)" \
      "passwd (>=1:4.17.4-2+deb13u1)" \
      "login.defs (>=1:4.17.4-2+deb13u1)" \
      "gzip (>=1.13-1+deb13u1)" \
      "libc-bin (>=2.41-12+deb13u6)" \
      "libc6 (>= 2.41-12+deb13u6)" \
      "libpcre2-8-0 (>=10.46-1~deb13u3)" \
      "libsqlite3-0 (>=3.46.1-7+deb13u2)" \
      "libzstd1 (>=1.5.7+dfsg-1+deb13u1)" \
      "perl-base (>=5.40.1-6+deb13u1)" \
      "zlib1g (>=1:1.3.dfsg+really1.3.1-1+deb13u1)" && \
    apt-get clean

RUN python -m ensurepip --version && \
    python -m pip uninstall -y pip setuptools wheel

# uv is only needed at build time: bind-mount it instead of copying it into the image,
# so the final image does not ship the uv/uvx binaries (and their vulnerable Rust deps)
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,from=uv,source=/uv,target=/bin/uv \
    --mount=type=bind,from=builder,source=/opt/requirements.txt,target=./requirements.txt \
    uv pip install -r requirements.txt \
      --index-strategy unsafe-best-match \
      --system && \
    # unstructured-inference depends on the GUI build of opencv, which needs libGL (mesa, llvm, libxml2, X11)
    # at runtime. Replace it with the headless build of the same version, so these libs are not shipped.
    OPENCV_VERSION=$(python -c "import importlib.metadata as m; print(m.version('opencv-python'))") && \
    uv pip uninstall --system opencv-python && \
    uv pip install --system --no-deps "opencv-python-headless==${OPENCV_VERSION}"

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,from=uv,source=/uv,target=/bin/uv \
    python -m spacy download en_core_web_sm --system && \
    python -m spacy download uk_core_news_sm --system

# creates a non-root user with an explicit UID and adds permission to access the app folder
# for more info, please refer to https://aka.ms/vscode-docker-python-configure-containers
RUN adduser -u 1001 --disabled-password --gecos "" appuser && \
    chown -R appuser /opt/app

USER appuser

# download embedding model
ENV BGE_EMBEDDING_MODEL_PATH=/home/appuser/bge-small-en

RUN python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('epam/bge-small-en', device='cpu').save('$BGE_EMBEDDING_MODEL_PATH')"

COPY --chown=appuser ./src ./

CMD [ "python3", "main.py" ]
