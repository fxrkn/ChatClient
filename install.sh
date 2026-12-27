#!/bin/sh
# Installs or updates ChatClient on Linux and macOS. No Python or Git needed:
#   curl -LsSf https://raw.githubusercontent.com/fxrkn/ChatClient/main/install.sh | sh
#
# uv (https://docs.astral.sh/uv) keeps the app in an environment of its own, with its own
# Python, and puts the `chatclient` command on the PATH. Characters, chats and settings are
# in the user data folder and are never touched.
#
# CHATCLIENT_SOURCE   install from somewhere else (a folder, another branch's zip)
# UV_NO_MODIFY_PATH   set to 1 to leave the PATH alone

set -eu

fail() {
    echo "error: $1" >&2
    exit 1
}

main() {
    source="${CHATCLIENT_SOURCE:-https://github.com/fxrkn/ChatClient/archive/refs/heads/main.zip}"

    if command -v uv >/dev/null 2>&1; then
        uv=uv
    else
        command -v curl >/dev/null 2>&1 || fail "curl is needed to download uv"
        echo "Getting uv, the installer ChatClient uses..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        uv="${UV_INSTALL_DIR:-${XDG_BIN_HOME:-$HOME/.local/bin}}/uv"
        [ -x "$uv" ] || fail "uv could not be installed, see https://docs.astral.sh/uv/getting-started/installation/"
    fi

    echo "Installing ChatClient (the first time takes a minute or two)..."
    "$uv" tool install --python 3.13 --force --reinstall-package chatclient \
        --refresh-package chatclient "$source" || fail "ChatClient was not installed (see above)"

    bin="$("$uv" tool dir --bin)"
    version="$("$bin/chatclient" --version)" || fail "ChatClient was installed but does not start"
    echo
    case ":$PATH:" in
        *":$bin:"*) echo "$version is ready. Start it with:  chatclient" ;;
        *)
            [ -n "${UV_NO_MODIFY_PATH:-}" ] || "$uv" tool update-shell || true
            echo "$version is ready. Open a new terminal and start it with:  chatclient"
            echo "(or now, here:  $bin/chatclient)"
            ;;
    esac
}

main
