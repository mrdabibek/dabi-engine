#!/usr/bin/env bash
# Verify that a terrain scene (SceneFile TerrainSpec -> dabi export
# -> .dabipak) renders in the Android emulator from a packed APK:
# fixture + mobile export + terrain-preserved probe -> terrain APK
# (via tools/build_android_apk.sh with the pak embedded into
# libdabi_runtime.so at build time through DABI_ANDROID_PAK ->
# crates/dabi_runtime/build.rs -> android_main manifest-guided pak
# load, embedded-demo fallback) -> install/launch on a headless
# x86_64 AVD (-gpu host; see docs/research/android-apk-slice.md for
# why the swiftshader_indirect mode is not used) -> screencap pixel
# gates.
#
# Why a separate script instead of a --terrain-verify section in
# tools/build_android_apk.sh: that script's interface is a single
# positional ABI argument plus env overrides, and its whole body is
# packaging (cargo/aapt2/dex/sign). It has no verify precedent, no
# flag-parsing loop, and no APK-path override. Adding emulator
# lifecycle + pixel gates there would risk the default build path
# every existing caller uses. This script is opt-in by invocation
# only (build_android_apk.sh unchanged, byte-for-byte), calls the
# build script twice (pristine APK without a pak, terrain APK with
# DABI_ANDROID_PAK set), and owns everything verify-specific
# (fixture, emulator start/kill, pixels), mirroring the
# build/verify split of tools/build_web.sh --verify.
#
# Usage:
#   tools/verify_android_terrain.sh [-h|--help]
#
# Env overrides:
#   ANDROID_SDK_HOME / ANDROID_HOME  SDK root (default: $HOME/Android/Sdk)
#   AVD_NAME          AVD to boot when none is running (default: first
#                     entry of `emulator -list-avds`)
#   OUT_DIR           pristine-APK dir passed to build_android_apk.sh
#                     (default: /tmp/opencode/android-apk)
#   DABI_ANDROID_APK  reuse this prebuilt PRISTINE APK instead of
#                     building it (the terrain APK is always built
#                     fresh with this run's pak embedded)
#   SKIP_APK_BUILD=1  reuse $OUT_DIR/dabi-runtime-x86_64-debug.apk
#                     as the pristine APK if present (still
#                     BLOCKED-fails if absent)
#   WORK_DIR          fixture/output dir (default:
#                     /tmp/opencode/android-terrain-verify)
#   SHOT_PATH         final screencap (default:
#                     /tmp/opencode/android_terrain.png)
#
# An already-running emulator is reused and NEVER killed; only an
# emulator started by this script is killed (EXIT trap). Missing
# emulator/adb/AVD/PIL is a loud BLOCKED failure (exit 1), never a
# silent pass. Pixel gates (settled frame, clear = (63,97,153)):
# non-clear > 2%, pale-green (below the status-bar strip) > 1000 px,
# red (embedded Box fallback) < 1000 px.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_HOME="${ANDROID_SDK_HOME:-${ANDROID_HOME:-$HOME/Android/Sdk}}"
EMULATOR_BIN="$SDK_HOME/emulator/emulator"
ADB_BIN="$SDK_HOME/platform-tools/adb"
OUT_DIR="${OUT_DIR:-/tmp/opencode/android-apk}"
WORK_DIR="${WORK_DIR:-/tmp/opencode/android-terrain-verify}"
SHOT_PATH="${SHOT_PATH:-/tmp/opencode/android_terrain.png}"
PACKAGE="io.dabi.runtime"
ACTIVITY="io.dabi.runtime.DabiNativeActivity"

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) sed -n '2,42p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

log() { echo "verify_android_terrain: $*"; }
blocked() { echo "verify_android_terrain: BLOCKED: $*" >&2; exit 1; }
fail() { echo "verify_android_terrain: FAIL: $*" >&2; exit 1; }

STARTED_EMU_PID=""
cleanup() {
  if [ -n "$STARTED_EMU_PID" ]; then
    log "killing emulator started by this script (pid $STARTED_EMU_PID) ..."
    timeout 15 "$ADB_BIN" emu kill >/dev/null 2>&1 || true
    sleep 2
    kill "$STARTED_EMU_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

# --- preflight: fail loudly, never silently pass -------------------
[ -x "$EMULATOR_BIN" ] || blocked "emulator binary missing/not executable: $EMULATOR_BIN (set ANDROID_SDK_HOME/ANDROID_HOME)"
[ -x "$ADB_BIN" ] || blocked "adb binary missing/not executable: $ADB_BIN (set ANDROID_SDK_HOME/ANDROID_HOME)"
python3 -c "import PIL" >/dev/null 2>&1 || blocked "python3 PIL unavailable (pip install --user pillow)"
command -v cargo >/dev/null 2>&1 || blocked "cargo not on PATH"
"$ADB_BIN" start-server >/dev/null 2>&1 || blocked "adb start-server failed"

AVD_NAME="${AVD_NAME:-}"
if [ -z "$AVD_NAME" ]; then
  AVD_NAME="$("$EMULATOR_BIN" -list-avds 2>/dev/null | head -n 1 || true)"
fi
[ -n "$AVD_NAME" ] || blocked "no AVDs listed by $EMULATOR_BIN -list-avds (set AVD_NAME)"
log "preflight ok: emulator=$EMULATOR_BIN adb=$ADB_BIN avd=$AVD_NAME"

# --- fixture: terrain-only project + mobile export + probe ---------
# Mirrors the terrain phase of tools/build_web.sh, with the mobile
# (ASTC) cook target — the Android-flavoured export target; the pak
# loader covers mobile-guided loads (dabi_runtime tests). The probe
# runs BEFORE any APK/emulator work: if export drops TerrainSpec,
# fail fast instead of debugging pixels.
mkdir -p "$WORK_DIR"
rm -rf "$WORK_DIR/proj" "$WORK_DIR/out"
log "scaffolding terrain fixture in $WORK_DIR/proj ..."
cargo run -q -p dabi_cli --locked --manifest-path "$ROOT/Cargo.toml" -- new "$WORK_DIR/proj" >/dev/null \
  || fail "dabi new (terrain fixture scaffold) failed"
python3 - "$WORK_DIR/proj/scenes/main.dabiscene" <<'PY'
import json, sys
fixture = {
    "format_version": 1,
    "scene": {"name": "android_terrain", "nodes": [], "meshes": [], "materials": []},
    "terrain": {
        "size": 32.0, "resolution": 32, "seed": 7, "octaves": 4,
        "base_height": 0.0, "amplitude": 4.0, "base_color": [0.4, 0.8, 0.3, 1.0],
    },
}
with open(sys.argv[1], "w") as fh:
    json.dump(fixture, fh, indent=2)
    fh.write("\n")
print(f"verify_android_terrain: terrain fixture -> {sys.argv[1]}")
PY
log "exporting terrain pak (--target mobile) ..."
cargo run -q -p dabi_cli --locked --manifest-path "$ROOT/Cargo.toml" -- export "$WORK_DIR/proj" --target mobile --out "$WORK_DIR/out" >/dev/null \
  || fail "dabi export --target mobile (terrain pak) failed"
PAK="$WORK_DIR/out/assets.dabipak"
[ -f "$PAK" ] || fail "terrain pak missing at $PAK after dabi export"
if ! python3 - "$PAK" <<'PY'
import hashlib, json, struct, sys
data = open(sys.argv[1], "rb").read()
if data[:8] != b"DABIPAK\0":
    print("verify_android_terrain: terrain probe: bad pak magic", file=sys.stderr)
    sys.exit(1)
(count,) = struct.unpack_from("<I", data, 12)
found = False
for i in range(count):
    off = 24 + i * 144
    poff, plen = struct.unpack_from("<QQ", data, off + 64)
    payload = data[poff:poff + plen]
    if hashlib.sha256(payload).hexdigest() != data[off + 80:off + 144].decode():
        continue
    try:
        obj = json.loads(payload)
    except Exception:
        continue
    if isinstance(obj, dict) and "scene" in obj and "format_version" in obj:
        found = obj.get("terrain") is not None
        print(f"verify_android_terrain: terrain probe: scene payload meshes={len(obj['scene'].get('meshes', []))} terrain_present={found}")
sys.exit(0 if found else 1)
PY
then
  fail "exported pak scene payload has NO terrain spec (dabi export dropped TerrainSpec)"
fi

# --- APK: pristine build (or reuse); terrain APK built below -----
PRISTINE_APK="${DABI_ANDROID_APK:-}"
if [ -n "$PRISTINE_APK" ]; then
  [ -f "$PRISTINE_APK" ] || blocked "DABI_ANDROID_APK set but missing: $PRISTINE_APK"
  log "reusing prebuilt APK: $PRISTINE_APK"
elif [ "${SKIP_APK_BUILD:-0}" = "1" ] && [ -f "$OUT_DIR/dabi-runtime-x86_64-debug.apk" ]; then
  PRISTINE_APK="$OUT_DIR/dabi-runtime-x86_64-debug.apk"
  log "reusing cached APK (SKIP_APK_BUILD=1): $PRISTINE_APK"
else
  log "building pristine APK via tools/build_android_apk.sh x86_64 ..."
  env -u DABI_ANDROID_PAK OUT_DIR="$OUT_DIR" "$ROOT/tools/build_android_apk.sh" x86_64 >/dev/null \
    || fail "tools/build_android_apk.sh x86_64 failed"
  PRISTINE_APK="$OUT_DIR/dabi-runtime-x86_64-debug.apk"
fi
[ -f "$PRISTINE_APK" ] || fail "pristine APK missing at $PRISTINE_APK"
log "pristine APK: $PRISTINE_APK ($(stat -c%s "$PRISTINE_APK") bytes, sha256=$(sha256sum "$PRISTINE_APK" | cut -d' ' -f1))"

# --- terrain APK: pak embedded into libdabi_runtime.so at build --
# android_main loads the DABI_ANDROID_PAK-embedded bytes first
# (crates/dabi_runtime/build.rs -> OUT_DIR/android_pak.bin ->
# include_bytes! in android_initial_scene_with); no APK asset
# surgery or re-signing needed. A dedicated OUT_DIR keeps the
# pristine cache APK and the terrain APK side by side; cargo
# rebuilds the .so because build.rs reruns on env change.
log "building terrain APK via tools/build_android_apk.sh x86_64 (DABI_ANDROID_PAK=$PAK) ..."
TERRAIN_OUT="$WORK_DIR/apk-terrain-out"
DABI_ANDROID_PAK="$PAK" OUT_DIR="$TERRAIN_OUT" "$ROOT/tools/build_android_apk.sh" x86_64 >/dev/null \
  || fail "tools/build_android_apk.sh x86_64 (terrain, DABI_ANDROID_PAK) failed"
TERRAIN_APK="$TERRAIN_OUT/dabi-runtime-x86_64-debug.apk"
[ -f "$TERRAIN_APK" ] || fail "terrain APK missing at $TERRAIN_APK"
log "terrain APK: $TERRAIN_APK ($(stat -c%s "$TERRAIN_APK") bytes, sha256=$(sha256sum "$TERRAIN_APK" | cut -d' ' -f1))"

# --- emulator: reuse a running one, else boot (and own) one --------
if "$ADB_BIN" devices 2>/dev/null | grep -qE "^emulator-[0-9]+\s+device"; then
  log "reusing already-running emulator (will NOT be killed by this script)"
else
  # -gpu host: the mode docs/research/android-apk-slice.md proved
  # renders on this host's AVD; swiftshader_indirect segfaulted the
  # emulator host at first SPIR-V validation there. Do NOT add
  # -no-boot-animation: emulator 37.3.10 rejects it as unknown.
  log "booting AVD $AVD_NAME headless (-gpu host) ..."
  setsid nohup "$EMULATOR_BIN" -avd "$AVD_NAME" -no-window -no-audio \
    -gpu host -no-snapshot-save >"$WORK_DIR/emulator.log" 2>&1 &
  STARTED_EMU_PID=$!
  BOOTED=0
  for _try in $(seq 1 36); do
    BOOT_PROP="$("$ADB_BIN" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r' || true)"
    if [ "$BOOT_PROP" = "1" ]; then BOOTED=1; break; fi
    sleep 5
  done
  [ "$BOOTED" -eq 1 ] || blocked "AVD $AVD_NAME did not reach sys.boot_completed=1 within 180s (see $WORK_DIR/emulator.log)"
  log "emulator booted (started by this script, pid $STARTED_EMU_PID)"
fi

# --- install + launch ----------------------------------------------
"$ADB_BIN" install -r "$TERRAIN_APK" >/dev/null \
  || fail "adb install -r $TERRAIN_APK failed"
log "installed; launching $PACKAGE/$ACTIVITY ..."
"$ADB_BIN" shell am start -n "$PACKAGE/$ACTIVITY" >/dev/null \
  || fail "adb shell am start -n $PACKAGE/$ACTIVITY failed"

# Poll screencaps (<=60s) until a settled frame: a corner at the
# runtime clear color means the app surface has presented (the very
# first screencap can still be the black splash window).
SETTLED=""
for _try in 1 2 3 4 5 6 7 8 9 10 11 12; do
  "$ADB_BIN" exec-out screencap -p >"$WORK_DIR/shot.png" 2>/dev/null || true
  if python3 - "$WORK_DIR/shot.png" <<'PY'
import sys
from PIL import Image
try:
    img = Image.open(sys.argv[1]).convert("RGB")
except Exception:
    sys.exit(1)
w, h = img.size
px = img.load()
clear = (63, 97, 153)
for cx, cy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
    r, g, b = px[cx, cy]
    if abs(r - clear[0]) <= 8 and abs(g - clear[1]) <= 8 and abs(b - clear[2]) <= 8:
        sys.exit(0)
sys.exit(1)
PY
  then
    SETTLED=1
    break
  fi
  sleep 5
done
[ -n "$SETTLED" ] || fail "no settled frame within 60s (clear-color corner never appeared; last shot $WORK_DIR/shot.png)"
cp "$WORK_DIR/shot.png" "$SHOT_PATH"
log "settled screencap: $SHOT_PATH"

# --- logcat evidence (adapter + which scene the runtime loaded) ----
log "logcat (dabi lines):"
"$ADB_BIN" logcat -d 2>/dev/null | grep -E "android_main|RustStdoutStderr: dabi" | tail -n 20 || true

# --- pixel gates -----------------------------------------------------
# Pale-green is counted BELOW the top status-bar strip (top h/12
# rows): status-bar icons alone measure ~2k pale-green px on this
# AVD at 1080x2400 and would false-pass a terrain gate. Full-frame
# green is still printed for transparency.
if python3 - "$SHOT_PATH" <<'PY'
import sys
from PIL import Image

path = sys.argv[1]
img = Image.open(path).convert("RGB")
w, h = img.size
px = img.load()
clear = (63, 97, 153)
tol = 8
skip_top = h // 12
total = clear_px = red_px = green_px = green_below_px = 0
for y in range(h):
    for x in range(w):
        r, g, b = px[x, y]
        total += 1
        if abs(r - clear[0]) <= tol and abs(g - clear[1]) <= tol and abs(b - clear[2]) <= tol:
            clear_px += 1
        elif r > 120 and r > g + 40 and r > b + 40:
            red_px += 1
        if g > 80 and g > r + 5 and g >= b:
            green_px += 1
            if y >= skip_top:
                green_below_px += 1
non_clear_pct = 100.0 * (total - clear_px) / total
print(f"verify_android_terrain: screenshot={path} size={w}x{h} total_px={total}")
print(f"verify_android_terrain: clear_px={clear_px} ({100.0 * clear_px / total:.2f}%) non_clear_pct={non_clear_pct:.2f}%")
print(f"verify_android_terrain: pale_green_px={green_px} pale_green_below_statusbar_px={green_below_px} (skip_top_rows={skip_top}) red_px={red_px}")
ok = non_clear_pct > 2.0 and green_below_px > 1000 and red_px < 1000
print("verify_android_terrain: VERIFY PASS" if ok else "verify_android_terrain: VERIFY FAIL")
sys.exit(0 if ok else 1)
PY
then
  log "terrain-on-Android verification PASS"
  exit 0
fi
fail "terrain pixel gates failed (see counts above; if red is high the embedded Box demo rendered instead of the pak terrain — check the logcat dabi lines above for which scene android_main loaded)"
