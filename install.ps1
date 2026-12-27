# Installs or updates ChatClient on Windows. No Python or Git needed:
#   irm https://raw.githubusercontent.com/fxrkn/ChatClient/main/install.ps1 | iex
#
# uv (https://docs.astral.sh/uv) keeps the app in an environment of its own, with its own
# Python, and puts the `chatclient` command on the PATH. Characters, chats and settings are
# in the user data folder and are never touched.
#
# CHATCLIENT_SOURCE   install from somewhere else (a folder, another branch's zip)
# UV_NO_MODIFY_PATH   set to 1 to leave the PATH alone

function Install-ChatClient {
    $ErrorActionPreference = 'Stop'
    $source = $env:CHATCLIENT_SOURCE
    if (-not $source) { $source = 'https://github.com/fxrkn/ChatClient/archive/refs/heads/main.zip' }

    $uv = (Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
    if (-not $uv) {
        Write-Host 'Getting uv, the installer ChatClient uses...'
        # (in a PowerShell of its own: its script may end the session it runs in)
        powershell -NoProfile -ExecutionPolicy Bypass -Command 'irm https://astral.sh/uv/install.ps1 | iex'
        $places = @($env:UV_INSTALL_DIR, $env:XDG_BIN_HOME, "$env:USERPROFILE\.local\bin")
        $uv = $places | Where-Object { $_ } | ForEach-Object { Join-Path $_ 'uv.exe' } |
            Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $uv) { throw 'uv could not be installed. See https://docs.astral.sh/uv/getting-started/installation/' }
    }

    Write-Host 'Installing ChatClient (the first time takes a minute or two)...'
    & $uv tool install --python 3.13 --force --reinstall-package chatclient --refresh-package chatclient $source
    if ($LASTEXITCODE -ne 0) { throw 'ChatClient was not installed (see above). If it is open, close it and try again.' }

    $bin = "$(& $uv tool dir --bin)".Trim()
    if (-not $env:UV_NO_MODIFY_PATH) { & $uv tool update-shell }  # terminals opened from now on
    if (($env:Path -split ';') -notcontains $bin) { $env:Path = "$bin;$env:Path" }  # and this one

    $version = & (Join-Path $bin 'chatclient.exe') --version
    if ($LASTEXITCODE -ne 0) { throw 'ChatClient was installed but does not start.' }
    Write-Host ''
    Write-Host "$version is ready. Start it with:  chatclient" -ForegroundColor Green
}

Install-ChatClient
