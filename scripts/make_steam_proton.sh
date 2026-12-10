#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
# Creates a Steam compatibility tool "<Proton> + avx2_to_avx1" next to an
# installed Proton, without copying it: everything is symlinked except the
# "proton" launcher, which gets three lines that route the game's wine64
# through scripts/a2a-wine when A2A_WRAP is set.
#
#   scripts/make_steam_proton.sh ~/.steam/steam/steamapps/common/"Proton 10.0"
#
# Then restart Steam, pick "<name> + avx2_to_avx1" in the game's
# Properties -> Compatibility, and set the launch options to (one line):
#
#   PRESSURE_VESSEL_FILESYSTEMS_RO=/path/to/avx2_to_avx1 A2A_WRAP=/path/to/avx2_to_avx1/scripts/a2a-wine %command%
#
# PRESSURE_VESSEL_FILESYSTEMS_RO makes the translator visible inside Steam's
# container (only the home directory is shared by default).
set -euo pipefail
src=${1:?path to an installed Proton (directory containing the "proton" script)}
src=$(cd "$src" && pwd)
[[ -f "$src/proton" ]] || { echo "no 'proton' script in $src" >&2; exit 1; }
steam_root=${STEAM_ROOT:-$HOME/.steam/root}
[[ -d "$steam_root" ]] || steam_root=$HOME/.local/share/Steam
name="$(basename "$src" | tr -c 'A-Za-z0-9._\n-' '_')-A2A"
dst="$steam_root/compatibilitytools.d/$name"
mkdir -p "$dst"

for f in "$src"/* "$src"/.[!.]*; do
    [[ -e "$f" ]] || continue
    b=$(basename "$f")
    case "$b" in
    proton | compatibilitytool.vdf) ;;
    toolmanifest.vdf) cp -f "$f" "$dst/$b" ;;
    *) ln -sfn "$f" "$dst/$b" ;;
    esac
done

python3 - "$src/proton" "$dst/proton" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
anchor = "    def path(self, d):"
patch = '''        # avx2_to_avx1: run the game's wine64 under DynamoRIO + the client
        if os.environ.get("A2A_WRAP"):
            os.environ["A2A_REAL_WINE"] = self.wine64_bin
            self.wine64_bin = os.environ["A2A_WRAP"]

'''
if "avx2_to_avx1:" not in s:
    if anchor not in s:
        sys.exit("unexpected proton script: '%s' not found" % anchor.strip())
    s = s.replace(anchor, patch + anchor, 1)
open(dst, "w").write(s)
PY
chmod +x "$dst/proton"

display="$(basename "$src") + avx2_to_avx1"
cat > "$dst/compatibilitytool.vdf" <<EOF
"compatibilitytools"
{
  "compat_tools"
  {
    "$name"
    {
      "install_path" "."
      "display_name" "$display"
      "from_oslist"  "windows"
      "to_oslist"    "linux"
    }
  }
}
EOF
echo "created $dst"
echo "restart Steam, choose \"$display\" in the game's Properties -> Compatibility"
