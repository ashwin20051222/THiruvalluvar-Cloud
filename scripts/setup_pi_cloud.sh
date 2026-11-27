#!/usr/bin/env bash
# Thiruvalluvar AI Pro — Raspberry Pi 64-bit (aarch64) setup script.
# Installs lightweight runtime/build dependencies (zero Python, zero 350 MB local ONNX download),
# initializes ~/.config/thiruvalluvar-ai-pro/secrets.toml template if absent, builds arm64 .deb, and installs it side-by-side.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/kural-build}"
export CARGO_INCREMENTAL=0

SKIP_APT=0
SKIP_BUILD=0

usage() {
    cat <<'EOF'
Usage: scripts/setup_pi_cloud.sh [OPTIONS]

Options:
  --skip-apt      Skip apt-get dependency installation
  --skip-build    Skip building the arm64 .deb package; install existing package in dist/packages/
  -h, --help      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-apt)
            SKIP_APT=1
            shift
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'ERROR: unknown option: %s\n' "$1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ "${CARGO_TARGET_DIR}" == *" "* ]]; then
    printf 'ERROR: CARGO_TARGET_DIR (%s) must not contain spaces (tikv-jemalloc-sys requirement).\n' "${CARGO_TARGET_DIR}" >&2
    exit 1
fi

log() {
    printf '[setup_pi_cloud] %s\n' "$*"
}

warn() {
    printf '[setup_pi_cloud][WARN] %s\n' "$*" >&2
}

ARCH="$(uname -m)"
if [[ "${ARCH}" != "aarch64" ]]; then
    warn "Host architecture is '${ARCH}' (expected Raspberry Pi OS 64-bit 'aarch64')."
fi

# ---------------------------------------------------------------------------
# 1. Lightweight Runtime & Optional Build Dependencies (NO 350 MB models)
# ---------------------------------------------------------------------------
if [[ "${SKIP_APT}" -eq 0 ]]; then
    if command -v apt-get >/dev/null 2>&1; then
        log "Updating apt package index and installing lightweight Raspberry Pi OS Cloud deps..."
        sudo apt-get update

        ALSA_RUNTIME_PKG="libasound2"
        if apt-cache show libasound2t64 >/dev/null 2>&1; then
            ALSA_RUNTIME_PKG="libasound2t64"
        fi

        APT_PKGS=(
            libwebkit2gtk-4.1-0
            libgtk-3-0
            "${ALSA_RUNTIME_PKG}"
            espeak-ng
            fonts-noto-core
            fonts-noto-extra
            alsa-utils
        )

        if [[ "${SKIP_BUILD}" -eq 0 ]]; then
            APT_PKGS+=(
                build-essential
                cmake
                pkg-config
                libwebkit2gtk-4.1-dev
                libgtk-3-dev
                libasound2-dev
            )
        fi

        sudo apt-get install -y --no-install-recommends "${APT_PKGS[@]}"
    else
        warn "apt-get not found; ensure WebKitGTK 4.1, GTK 3, ALSA, espeak-ng, Noto fonts, and alsa-utils are installed."
    fi
fi

# ---------------------------------------------------------------------------
# 2. Cloud API Secrets Template (~/.config/thiruvalluvar-ai-pro/secrets.toml)
# ---------------------------------------------------------------------------
CONFIG_DIR="${HOME}/.config/thiruvalluvar-ai-pro"
SECRETS_FILE="${CONFIG_DIR}/secrets.toml"

if [[ ! -f "${SECRETS_FILE}" ]]; then
    mkdir -p "${CONFIG_DIR}"
    chmod 700 "${CONFIG_DIR}"
    cat > "${SECRETS_FILE}" <<'EOF'
# Thiruvalluvar AI Pro API secrets (chmod 600).
# Add one or more API keys to the arrays below. Leave unused arrays empty [].
# Never commit real API keys to version control.

[cloud]
enabled = true
skip_local_onnx = true
reasoning_order = ["nvidia_nim", "gemini", "opencode", "openrouter"]

nvidia_nim_api_keys = []
gemini_api_keys = []
opencode_api_keys = []
openrouter_api_keys = []
EOF
    chmod 600 "${SECRETS_FILE}"
    log "Created secrets template at ${SECRETS_FILE} (mode 600)."
    cat <<EOF
[setup_pi_cloud] NEXT STEP — Add your cloud API keys to:
  ${SECRETS_FILE}
For example:
  nvidia_nim_api_keys = ["your-nvidia-nim-key"]
  gemini_api_keys = ["your-gemini-key"]
  opencode_api_keys = ["your-opencode-key"]
  openrouter_api_keys = ["your-openrouter-key"]
EOF
else
    chmod 600 "${SECRETS_FILE}" 2>/dev/null || true
    log "Existing secrets file preserved at ${SECRETS_FILE}."
fi

# ---------------------------------------------------------------------------
# 3. Build & Install Native arm64 .deb (Side-by-Side Desktop App + Medallion Icon)
# ---------------------------------------------------------------------------
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    if ! command -v cargo >/dev/null 2>&1; then
        if [[ -x "${HOME}/.cargo/bin/cargo" ]]; then
            export PATH="${HOME}/.cargo/bin:${PATH}"
        else
            log "Cargo not found; installing stable rustup toolchain..."
            curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
            export PATH="${HOME}/.cargo/bin:${PATH}"
        fi
    fi

    log "Building arm64 .deb package via packaging/linux/build_deb.sh --arch arm64 --build..."
    (
        cd "${ROOT_DIR}"
        "${ROOT_DIR}/packaging/linux/build_deb.sh" --arch arm64 --build
    )
fi

PKG_DIR="${ROOT_DIR}/dist/packages"
DEB_PKG="$(ls -1t "${PKG_DIR}"/thiruvalluvar-ai-pro_*_arm64.deb 2>/dev/null | head -n1 || true)"
if [[ -z "${DEB_PKG}" ]] || [[ ! -f "${DEB_PKG}" ]]; then
    printf 'ERROR: no arm64 .deb package found in %s\n' "${PKG_DIR}" >&2
    exit 1
fi

log "Installing ${DEB_PKG} via apt-get..."
if ! sudo apt-get install -y "${DEB_PKG}"; then
    warn "apt-get install failed for ${DEB_PKG}; falling back to dpkg -i + apt-get -f install."
    sudo dpkg -i "${DEB_PKG}"
    sudo apt-get -f install -y
fi

log "Pi Pro setup complete. Launch 'thiruvalluvar-ai-pro' or verify keys via 'thiruvalluvar-ai-pro-cli cloud-test'."

