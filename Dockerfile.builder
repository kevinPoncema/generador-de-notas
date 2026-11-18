FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

# Dependencias C/C++ para whisper.cpp, bindings de PulseAudio y OpenSSL
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl build-essential cmake clang libclang-dev \
    pkg-config libpulse-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Instalar toolchain estable y dar permisos para correr como usuario no-root
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable \
    && mkdir -p /usr/local/cargo/registry /usr/local/cargo/git \
    && chmod -R a+rwX /usr/local/cargo /usr/local/rustup

WORKDIR /workspace
