# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
# Sourced by a2a-wine and a2a-run.  A2A_DIAG=1 turns on crash diagnostics:
#   - one log file per launch in ${A2A_LOGDIR:-$HOME/a2a-logs}
#     (or the file named by A2A_LOG)
#   - header: system, CPU, build checksums, options, relevant environment
#   - DynamoRIO warnings/errors and client reports (-trace_unhandled) on stderr
#   - for Wine: WINEDEBUG=${A2A_WINEDEBUG:-+seh,+loaddll,err+all}
#   - footer: exit status / fatal signal; huge logs are trimmed to head + tail
#
# Expects: drrun, drlib, client, patched, dr_opts[], cl_opts[] set by the caller.
# Provides: a2a_diag_setup <program> [args...], a2a_diag_run <command...>

a2a_diag_on() { [[ "${A2A_DIAG:-0}" == 1 ]]; }

a2a_diag_setup() {
    a2a_diag_on || return 0
    local prog="${1:-unknown}" name exe
    # name the log after the game executable if one is on the command line
    for exe in "$@"; do
        case "$exe" in *.exe|*.EXE) prog=$exe ;; esac
    done
    name=$(basename -- "$prog" | tr -c 'A-Za-z0-9._\n-' '_')
    if [[ -z "${A2A_LOG:-}" ]]; then
        local dir=${A2A_LOGDIR:-$HOME/a2a-logs}
        mkdir -p "$dir" 2>/dev/null || dir=/tmp
        export A2A_LOG="$dir/${name}-$(date +%Y%m%d-%H%M%S)-$$.log"
    fi
    dr_opts+=(-stderr_mask 15 -msgbox_mask 0)
    cl_opts+=(-trace_unhandled)
    if [[ -n "${A2A_DIAG_WINE:-}" ]]; then
        export WINEDEBUG=${A2A_WINEDEBUG:-+seh,+loaddll,err+all}
    fi
    {
        echo "===== a2a diagnostic log ====="
        echo "date:      $(date '+%F %T %z')"
        echo "kernel:    $(uname -srm)"
        echo "distro:    $(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-?}")"
        echo "glibc:     $(ldd --version 2>/dev/null | head -1)"
        echo "cpu:       $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
        echo "cpu flags: $(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' |
                          grep -xE 'avx|avx2|fma|bmi1|bmi2|f16c|movbe|abm|fsgsbase' | tr '\n' ' ')"
        echo "cores:     $(nproc)  mem: $(awk '/MemTotal/{print int($2/1024)" MB"}' /proc/meminfo)"
        echo "in container: $([[ -e /run/pressure-vessel || -n "${PRESSURE_VESSEL_RUNTIME:-}" ]] && echo yes || echo no)"
        echo "drrun:     $drrun"
        echo "libdynamorio: $drlib ($(md5sum "$drlib" 2>/dev/null | cut -c1-12)) patched=$patched"
        echo "client:    $client ($(md5sum "$client" 2>/dev/null | cut -c1-12))"
        echo "dr opts:   ${dr_opts[*]}"
        echo "client opts: ${cl_opts[*]}"
        echo "command:   $*"
        echo "cwd:       $PWD"
        echo "--- environment ---"
        env | grep -E '^(A2A_|WINE|PROTON|DXVK|VKD3D|PW_|STEAM_COMPAT|SteamAppId|SteamGameId|LD_PRELOAD|LD_LIBRARY_PATH|__GL|MESA|RADV)' | sort
        echo "===== output ====="
    } >> "$A2A_LOG" 2>/dev/null
    echo "a2a: diagnostic log -> $A2A_LOG" >&2
}

# Runs the command with stdout+stderr copied to the log, then records how it ended.
a2a_diag_run() {
    local start rc sig
    start=$(date +%s)
    "$@" > >(tee -a "$A2A_LOG") 2> >(tee -a "$A2A_LOG" >&2)
    rc=$?
    {
        echo "===== end ====="
        if (( rc > 128 )); then
            sig=$(kill -l $((rc - 128)) 2>/dev/null)
            echo "exit: $rc (killed by SIG$sig)"
        else
            echo "exit: $rc"
        fi
        echo "run time: $(( $(date +%s) - start )) s"
        # leftover core dumps or crash reports mentioned by DynamoRIO
        ls -1t /tmp/*.ldmp /tmp/dynamorio* 2>/dev/null | head -5 | sed 's/^/dr file: /'
    } >> "$A2A_LOG" 2>/dev/null
    sleep 1
    # keep logs mailable: first 20 MB + last 60 MB
    local size
    size=$(stat -c %s "$A2A_LOG" 2>/dev/null || echo 0)
    if (( size > 100 * 1024 * 1024 )); then
        { head -c $((20 * 1024 * 1024)) "$A2A_LOG"
          printf '\n\n===== %d bytes trimmed =====\n\n' $((size - 80 * 1024 * 1024))
          tail -c $((60 * 1024 * 1024)) "$A2A_LOG"; } > "$A2A_LOG.tmp" && mv "$A2A_LOG.tmp" "$A2A_LOG"
    fi
    echo "a2a: diagnostic log saved: $A2A_LOG (exit $rc)" >&2
    return $rc
}
