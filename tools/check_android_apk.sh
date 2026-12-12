#!/usr/bin/env bash
# Structural (NO-EXECUTION) verification that a terrain pak is
# embedded verbatim in libdabi_runtime.so inside an Android APK
# built by tools/build_android_apk.sh for a non-x86_64 ABI
# (default: arm64): fixture + mobile export (duplicated from
# tools/verify_android_terrain.sh — see note below) -> terrain
# APK with DABI_ANDROID_PAK set -> python zipfile/hashlib checks
# that the .so bytes contain the scene payload verbatim -> a
# pristine rebuild (env unset) as negative control -> apksigner
# verify. NO emulator/device is started and no ARM code runs:
# this proves pak embedding + packaging shape only. Rendering
# evidence remains the x86_64 emulator proof in
# tools/verify_android_terrain.sh (docs/research/android-terrain-probe.md).
#
# Why standalone instead of a section in verify_android_terrain.sh:
# that script owns emulator lifecycle + pixel gates for x86_64 and
# must stay byte-stable for its existing callers; this checker has
# different preflight (NDK clang/build-tools, no emulator/adb/PIL),
# different OUT_DIR/WORK_DIR defaults, and a negative-control build.
# The ~20-line fixture generation is deliberately DUPLICATED from
# verify_android_terrain.sh (dabi new + terrain SceneFile inject +
# export --target mobile + pak probe) rather than refactored into a
# shared helper: the two scripts diverge in everything after the
# fixture, and a shared sourced file would couple their failure
# modes. Duplication in tools/ is acceptable; keep the fixture
# JSON/probe in sync manually if either changes.
#
# Usage:
#   tools/check_android_apk.sh [arm64|x86_64]     (default: arm64)
#   tools/check_android_apk.sh -h|--help
#
# Env overrides:
#   ANDROID_SDK_HOME / ANDROID_HOME  SDK root (default: $HOME/Android/Sdk)
#   ANDROID_NDK_HOME  NDK root (default: newest dir under <sdk>/ndk)
#   API_LEVEL         clang/manifest API (default: 28, mirrors build script)
#   TARGET_SDK        manifest targetSdk (default: 34)
#   OUT_DIR           TERRAIN APK dir (default:
#                     /tmp/opencode/android-<abi>-check, e.g.
#                     /tmp/opencode/android-arm64-check)
#   PRISTINE_OUT_DIR  negative-control APK dir (default:
#                     $WORK_DIR/apk-pristine-out)
#   WORK_DIR          fixture/logs dir (default:
#                     /tmp/opencode/android-<abi>-check-work)
#   REFERENCE_APK     known-good APK whose zip entry names (modulo
#                     ABI dir) the terrain APK is compared against
#                     (default:
#                     /tmp/opencode/android-terrain-verify/apk-terrain-out/dabi-runtime-x86_64-debug.apk;
#                     if absent, only the expected-entry subset is gated)
#
# Exit code: 0 iff every check PASSes; 1 on any FAIL or BLOCKED
# preflight (missing NDK clang/build-tools/python3/cargo/rust
# target — loud on stderr, never a silent pass); 2 on usage error.
set -euo pipefail

log() { echo "check_android_apk: $*"; }
blocked() { echo "check_android_apk: BLOCKED: $*" >&2; exit 1; }
fail() { echo "check_android_apk: FAIL: $*" >&2; exit 1; }
usage() { sed -n '2,52p' "$0"; exit 0; }

ABI_ARG="${1:-arm64}"
case "$ABI_ARG" in
  -h|--help) usage ;;
  arm64)   ABI_DIR="arm64-v8a"; TRIPLE="aarch64-linux-android" ;;
  x86_64)  ABI_DIR="x86_64";    TRIPLE="x86_64-linux-android" ;;
  *) echo "check_android_apk: usage: $0 [arm64|x86_64]" >&2; exit 2 ;;
esac
# Reject extra positional args (usage errors must be loud).
[ $# -le 1 ] || { echo "check_android_apk: unexpected extra argument: $2" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_HOME="${ANDROID_SDK_HOME:-${ANDROID_HOME:-$HOME/Android/Sdk}}"
NDK_HOME="${ANDROID_NDK_HOME:-}"
if [ -z "$NDK_HOME" ]; then
  NDK_HOME="$(ls -d "$SDK_HOME"/ndk/*/ 2>/dev/null | sort -V | tail -1 || true)"
  NDK_HOME="${NDK_HOME%/}"
fi
API_LEVEL="${API_LEVEL:-28}"
TARGET_SDK="${TARGET_SDK:-34}"
OUT_DIR="${OUT_DIR:-/tmp/opencode/android-${ABI_ARG}-check}"
WORK_DIR="${WORK_DIR:-/tmp/opencode/android-${ABI_ARG}-check-work}"
PRISTINE_OUT_DIR="${PRISTINE_OUT_DIR:-$WORK_DIR/apk-pristine-out}"
REFERENCE_APK="${REFERENCE_APK:-/tmp/opencode/android-terrain-verify/apk-terrain-out/dabi-runtime-x86_64-debug.apk}"
LIB_NAME="dabi_runtime"

LLVM_BIN="$NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
BUILD_TOOLS="$(ls -d "$SDK_HOME"/build-tools/*/ 2>/dev/null | sort -V | tail -1 || true)"
BUILD_TOOLS="${BUILD_TOOLS%/}"
PLATFORM_JAR="$SDK_HOME/platforms/android-$TARGET_SDK/android.jar"
CLANG="$LLVM_BIN/${TRIPLE}${API_LEVEL}-clang"

# --- preflight: fail loud BLOCKED, never silently pass -------------
command -v python3 >/dev/null 2>&1 || blocked "python3 not on PATH"
command -v cargo >/dev/null 2>&1 || blocked "cargo not on PATH"
command -v javac >/dev/null 2>&1 || blocked "javac not on PATH (build_android_apk.sh needs JDK for the stub dex)"
[ -n "$NDK_HOME" ] && [ -d "$NDK_HOME" ] || blocked "NDK not found under $SDK_HOME/ndk (set ANDROID_NDK_HOME)"
[ -x "$CLANG" ] || blocked "NDK clang missing/not executable: $CLANG (API_LEVEL=$API_LEVEL; ls $SDK_HOME/ndk/*/toolchains/llvm/prebuilt/*/bin/${TRIPLE}${API_LEVEL}-clang)"
[ -n "$BUILD_TOOLS" ] && [ -d "$BUILD_TOOLS" ] || blocked "no build-tools under $SDK_HOME/build-tools"
for tool in "$BUILD_TOOLS/aapt2" "$BUILD_TOOLS/zipalign" "$BUILD_TOOLS/d8" "$BUILD_TOOLS/apksigner"; do
  [ -x "$tool" ] || blocked "build-tools component missing/not executable: $tool"
done
[ -e "$PLATFORM_JAR" ] || blocked "platform jar missing: $PLATFORM_JAR (TARGET_SDK=$TARGET_SDK)"
rustup target list --installed 2>/dev/null | grep -qx "$TRIPLE" \
  || blocked "rust target $TRIPLE not installed (rustup target add $TRIPLE)"
log "preflight ok: abi=$ABI_ARG abi_dir=$ABI_DIR triple=$TRIPLE clang=$CLANG build_tools=$BUILD_TOOLS python3=$(command -v python3)"

mkdir -p "$WORK_DIR" "$OUT_DIR" "$PRISTINE_OUT_DIR"

# --- fixture (DUPLICATED from verify_android_terrain.sh) ----------
# dabi new + terrain SceneFile inject + export --target mobile.
# Duplication is deliberate (see header note); keep in sync manually.
rm -rf "$WORK_DIR/proj" "$WORK_DIR/out"
log "scaffolding terrain fixture in $WORK_DIR/proj ..."
cargo run -q -p dabi_cli --locked --manifest-path "$ROOT/Cargo.toml" -- new "$WORK_DIR/proj" \
  >"$WORK_DIR/fixture-new.log" 2>&1 \
  || { tail -n 50 "$WORK_DIR/fixture-new.log" >&2; fail "dabi new (terrain fixture scaffold) failed; log $WORK_DIR/fixture-new.log"; }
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
print(f"check_android_apk: terrain fixture -> {sys.argv[1]}")
PY
log "exporting terrain pak (--target mobile) ..."
cargo run -q -p dabi_cli --locked --manifest-path "$ROOT/Cargo.toml" -- export "$WORK_DIR/proj" --target mobile --out "$WORK_DIR/out" \
  >"$WORK_DIR/fixture-export.log" 2>&1 \
  || { tail -n 50 "$WORK_DIR/fixture-export.log" >&2; fail "dabi export --target mobile (terrain pak) failed; log $WORK_DIR/fixture-export.log"; }
PAK="$WORK_DIR/out/assets.dabipak"
[ -f "$PAK" ] || fail "terrain pak missing at $PAK after dabi export"
log "terrain pak: $PAK ($(stat -c%s "$PAK") bytes)"

# --- pak probe (pattern copied from verify_android_terrain.sh) ----
# Standard-layout v1 pak: 24-byte header (magic at 0, entry count at
# 12), then 144-byte index entries (name hex at +0..64, payload
# off/len at +64, payload sha256 hex ascii at +80..144). Emits a
# sidecar + the raw scene payload bytes for the structural check.
PAYLOAD_BIN="$WORK_DIR/scene_payload.bin"
PROBE_JSON="$WORK_DIR/pak_probe.json"
if ! python3 - "$PAK" "$PAYLOAD_BIN" "$PROBE_JSON" <<'PY'
import hashlib, json, struct, sys
pak_path, payload_out, sidecar_out = sys.argv[1], sys.argv[2], sys.argv[3]
data = open(pak_path, "rb").read()
if data[:8] != b"DABIPAK\0":
    print("check_android_apk: pak probe: bad pak magic", file=sys.stderr)
    sys.exit(1)
(count,) = struct.unpack_from("<I", data, 12)
scene = None
scene_key = None
for i in range(count):
    off = 24 + i * 144
    entry_name = data[off:off + 64].split(b"\x00")[0].decode()
    poff, plen = struct.unpack_from("<QQ", data, off + 64)
    payload = data[poff:poff + plen]
    if hashlib.sha256(payload).hexdigest() != data[off + 80:off + 144].decode():
        continue
    try:
        obj = json.loads(payload)
    except Exception:
        continue
    if not isinstance(obj, dict):
        continue
    if "scene_key" in obj and "target" in obj:
        scene_key = obj["scene_key"]
    elif "scene" in obj and "format_version" in obj:
        scene = (entry_name, payload)
if scene is None:
    print("check_android_apk: pak probe: no scene payload entry found", file=sys.stderr)
    sys.exit(1)
entry_name, payload = scene
if scene_key is None:
    scene_key = entry_name
terrain_present = json.loads(payload).get("terrain") is not None
with open(payload_out, "wb") as fh:
    fh.write(payload)
sidecar = {
    "entry_count": count,
    "scene_key": scene_key,
    "scene_entry_name": entry_name,
    "scene_payload_sha256": hashlib.sha256(payload).hexdigest(),
    "scene_payload_len": len(payload),
    "terrain_present": terrain_present,
}
with open(sidecar_out, "w") as fh:
    json.dump(sidecar, fh, indent=2)
    fh.write("\n")
print(f"check_android_apk: pak probe: entries={count} scene_key={scene_key} "
      f"payload_len={len(payload)} terrain_present={terrain_present}")
sys.exit(0 if terrain_present else 1)
PY
then
  fail "exported pak scene payload has NO terrain spec (dabi export dropped TerrainSpec)"
fi

# --- terrain APK: pak embedded at build time -----------------------
log "building terrain APK via tools/build_android_apk.sh $ABI_ARG (DABI_ANDROID_PAK=$PAK, OUT_DIR=$OUT_DIR) ..."
if ! DABI_ANDROID_PAK="$PAK" OUT_DIR="$OUT_DIR" "$ROOT/tools/build_android_apk.sh" "$ABI_ARG" \
      >"$WORK_DIR/build-terrain.log" 2>&1; then
  tail -n 100 "$WORK_DIR/build-terrain.log" >&2
  fail "tools/build_android_apk.sh $ABI_ARG (terrain, DABI_ANDROID_PAK) failed; full log $WORK_DIR/build-terrain.log"
fi
tail -n 5 "$WORK_DIR/build-terrain.log" || true
TERRAIN_APK="$OUT_DIR/dabi-runtime-${ABI_DIR}-debug.apk"
[ -f "$TERRAIN_APK" ] || fail "terrain APK missing at $TERRAIN_APK after build"
TERRAIN_SHA="$(sha256sum "$TERRAIN_APK" | cut -d' ' -f1)"
log "terrain APK: $TERRAIN_APK ($(stat -c%s "$TERRAIN_APK") bytes, sha256=$TERRAIN_SHA)"

# --- pristine APK: negative control (env unset, different dir) -----
log "building pristine APK via tools/build_android_apk.sh $ABI_ARG (env -u DABI_ANDROID_PAK, OUT_DIR=$PRISTINE_OUT_DIR) ..."
if ! env -u DABI_ANDROID_PAK OUT_DIR="$PRISTINE_OUT_DIR" "$ROOT/tools/build_android_apk.sh" "$ABI_ARG" \
      >"$WORK_DIR/build-pristine.log" 2>&1; then
  tail -n 100 "$WORK_DIR/build-pristine.log" >&2
  fail "tools/build_android_apk.sh $ABI_ARG (pristine negative control) failed; full log $WORK_DIR/build-pristine.log"
fi
tail -n 5 "$WORK_DIR/build-pristine.log" || true
PRISTINE_APK="$PRISTINE_OUT_DIR/dabi-runtime-${ABI_DIR}-debug.apk"
[ -f "$PRISTINE_APK" ] || fail "pristine APK missing at $PRISTINE_APK after build"
PRISTINE_SHA="$(sha256sum "$PRISTINE_APK" | cut -d' ' -f1)"
log "pristine APK: $PRISTINE_APK ($(stat -c%s "$PRISTINE_APK") bytes, sha256=$PRISTINE_SHA)"

# --- structural checks (python3 stdlib only) -----------------------
FAILURES=0
if python3 - "$TERRAIN_APK" "$PRISTINE_APK" "$ABI_DIR" "$PAK" "$PAYLOAD_BIN" "$PROBE_JSON" "$REFERENCE_APK" <<'PY'
import hashlib, json, os, sys, zipfile

terrain_apk, pristine_apk, abi_dir, pak_path = sys.argv[1:5]
payload_path, probe_path, reference_apk = sys.argv[5:8]
lib_entry = f"lib/{abi_dir}/libdabi_runtime.so"
failures = []

def check(name, ok, evidence):
    verdict = "PASS" if ok else "FAIL"
    print(f"check_android_apk: [{verdict}] {name} :: {evidence}")
    if not ok:
        failures.append(name)

def sha256_hex(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

probe = json.load(open(probe_path))
scene_key = probe["scene_key"]
payload_sha = probe["scene_payload_sha256"]
payload = open(payload_path, "rb").read()
pak_filename = os.path.basename(pak_path)
first64 = payload[:64]
distinct = payload[64:256] if len(payload) > 256 else payload

# (a) valid zip + exact lib entry, size sanity
terrain_so = pristine_so = None
terrain_names = pristine_names = None
for label, apk in (("terrain", terrain_apk), ("pristine", pristine_apk)):
    try:
        z = zipfile.ZipFile(apk)
        bad = z.testzip()
        names = z.namelist()
        ok_zip = bad is None
    except Exception as exc:
        check(f"a-{label}-zip-valid", False, f"{apk} not a valid zip: {exc}")
        continue
    check(f"a-{label}-zip-valid", ok_zip, f"{apk} entries={len(names)} testzip_bad={bad}")
    if lib_entry not in names:
        check(f"a-{label}-lib-present", False, f"expected {lib_entry}; entries={sorted(names)}")
        continue
    info = z.getinfo(lib_entry)
    blob = z.read(lib_entry)
    check(f"a-{label}-lib-present", len(blob) == info.file_size,
          f"{lib_entry} uncompressed={info.file_size} compressed={info.compress_size}")
    check(f"a-{label}-lib-size-gt1mb", info.file_size > 1024 * 1024,
          f"{lib_entry} size={info.file_size} bytes (>1MB required)")
    if label == "terrain":
        terrain_so, terrain_names = blob, names
    else:
        pristine_so, pristine_names = blob, names

# (b) pak embedding proof inside the terrain .so
if terrain_so is not None:
    off_full = terrain_so.find(payload)
    off_first64 = terrain_so.find(first64)
    off_key = terrain_so.find(scene_key.encode("ascii"))
    off_sha = terrain_so.find(payload_sha.encode("ascii"))
    off_distinct = terrain_so.find(distinct)
    check("b-payload-full-verbatim", off_full >= 0,
          f"full scene payload ({len(payload)} B) offset={off_full}")
    check("b-payload-first64-verbatim", off_first64 >= 0,
          f"first 64 payload bytes offset={off_first64}")
    check("b-scene-key-hex-ascii", off_key >= 0,
          f"scene_key={scene_key} offset={off_key}")
    check("b-payload-sha256-hex-ascii", off_sha >= 0,
          f"payload_sha256={payload_sha} offset={off_sha}")
    check("b-payload-distinct-slice", off_distinct >= 0,
          f"payload[64:256] offset={off_distinct}")
    # Filename presence in the .so would prove nothing on its own;
    # the gate above requires payload bytes. Report it, do not gate on it.
    print(f"check_android_apk: [INFO] b-pak-filename-not-proof :: "
          f"pak filename {pak_filename!r} in .so at offset={terrain_so.find(pak_filename.encode())} "
          f"(ignored as evidence; payload-byte offsets above are the proof)")

# (c) negative control: pristine .so must NOT contain the payload
if pristine_so is not None:
    off_full_p = pristine_so.find(payload)
    off_key_p = pristine_so.find(scene_key.encode("ascii"))
    off_sha_p = pristine_so.find(payload_sha.encode("ascii"))
    off_distinct_p = pristine_so.find(distinct)
    off_first64_p = pristine_so.find(first64)
    check("c-negative-absent-full-payload", off_full_p == -1,
          f"full payload search in pristine .so offset={off_full_p} (must be -1)")
    check("c-negative-absent-scene-key", off_key_p == -1,
          f"scene_key search in pristine .so offset={off_key_p} (must be -1)")
    check("c-negative-absent-payload-sha", off_sha_p == -1,
          f"payload sha256 hex search in pristine .so offset={off_sha_p} (must be -1)")
    check("c-negative-absent-distinct-slice", off_distinct_p == -1,
          f"payload[64:256] search in pristine .so offset={off_distinct_p} (must be -1)")
    print(f"check_android_apk: [INFO] c-negative-first64 :: "
          f"generic first-64-bytes offset in pristine .so={off_first64_p} "
          f"(informational only; the distinctive/full-payload gates above are decisive)")

# (d) APK entry sanity (+ comparison vs x86_64 known-good when present)
expected = {"AndroidManifest.xml", "classes.dex", lib_entry,
            f"lib/{abi_dir}/libc++_shared.so"}
if terrain_names is not None:
    missing = sorted(expected - set(terrain_names))
    check("d-expected-entries", not missing,
          f"missing={missing} all_entries={sorted(terrain_names)}")
    if os.path.exists(reference_apk):
        try:
            with zipfile.ZipFile(reference_apk) as rz:
                ref_names = rz.namelist()

            def norm(names, abi):
                return sorted(f"lib/<ABI>/{n.split('/', 2)[2]}" if n.startswith(f"lib/{abi}/") else n
                              for n in names)

            ref_abi = None
            for n in ref_names:
                if n.endswith("/libdabi_runtime.so") and n.startswith("lib/"):
                    ref_abi = n.split("/")[1]
            our_norm = norm(terrain_names, abi_dir)
            ref_norm = norm(ref_names, ref_abi) if ref_abi else sorted(ref_names)
            only_terrain = sorted(set(our_norm) - set(ref_norm))
            only_ref = sorted(set(ref_norm) - set(our_norm))
            check("d-entries-match-reference-modulo-abi", not only_terrain and not only_ref,
                  f"reference={reference_apk} only_in_terrain={only_terrain} only_in_reference={only_ref} "
                  f"normalized_entries={our_norm}")
        except Exception as exc:
            check("d-entries-match-reference-modulo-abi", False, f"reference comparison failed: {exc}")
    else:
        print(f"check_android_apk: [INFO] d-reference-absent :: {reference_apk} not present; "
              f"expected-entry subset gate only")

print(f"check_android_apk: terrain_apk_sha256={sha256_hex(terrain_apk)} size={os.path.getsize(terrain_apk)}")
print(f"check_android_apk: pristine_apk_sha256={sha256_hex(pristine_apk)} size={os.path.getsize(pristine_apk)}")
print(f"check_android_apk: structural failures={len(failures)} {failures}")
sys.exit(1 if failures else 0)
PY
then
  log "structural checks (a-d): PASS"
else
  FAILURES=$((FAILURES + 1))
  log "structural checks (a-d): FAIL (see lines above)"
fi

# (e) apksigner verify on the terrain APK
log "running apksigner verify on terrain APK ..."
if "$BUILD_TOOLS/apksigner" verify --verbose "$TERRAIN_APK" >"$WORK_DIR/apksigner.log" 2>&1; then
  log "[PASS] e-apksigner-verify :: $(head -n 1 "$WORK_DIR/apksigner.log")"
else
  tail -n 50 "$WORK_DIR/apksigner.log" >&2 || true
  log "[FAIL] e-apksigner-verify :: apksigner verify failed (log $WORK_DIR/apksigner.log)"
  FAILURES=$((FAILURES + 1))
fi

# --- summary ---------------------------------------------------------
if [ "$FAILURES" -eq 0 ]; then
  log "CHECK PASS (structural only, NO arm64 execution evidence): abi=$ABI_ARG terrain_apk=$TERRAIN_APK sha256=$TERRAIN_SHA pristine_apk=$PRISTINE_APK sha256=$PRISTINE_SHA"
  log "logs: terrain=$WORK_DIR/build-terrain.log pristine=$WORK_DIR/build-pristine.log apksigner=$WORK_DIR/apksigner.log probe=$PROBE_JSON"
  exit 0
fi
log "CHECK FAIL: $FAILURES failing stage(s); terrain_apk=$TERRAIN_APK sha256=$TERRAIN_SHA pristine_apk=$PRISTINE_APK sha256=$PRISTINE_SHA"
log "logs: terrain=$WORK_DIR/build-terrain.log pristine=$WORK_DIR/build-pristine.log apksigner=$WORK_DIR/apksigner.log probe=$PROBE_JSON"
exit 1
