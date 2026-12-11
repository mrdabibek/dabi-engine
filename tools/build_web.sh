#!/usr/bin/env bash
# Build the Dabi web runtime (ADR-0013 slice 1): wasm32 cdylib ->
# wasm-bindgen --target web bundle + static shell, optionally
# verified end-to-end in headless Chromium (WebGL2/SwiftShader path,
# the CI-runnable gate; WebGPU execution stays a named-device gate,
# BLOCKED headless on the probe host — docs/research/web-wasm-probe.md §5.3).
#
# Usage:
#   tools/build_web.sh [--release] [--verify] [--out DIR]
#
# Defaults: debug build into dist-web/ (fast iteration; no perf/size
# claims are made from debug or SwiftShader artifacts, spec §12.1).
# --release passes --release to cargo. --verify serves the bundle and
# runs TWO headless-Chromium phases (3 attempts each): the embedded
# demo ("/"), then a REAL desktop-cooked pak fetched over HTTP
# ("/?scene=scene.dabipak", starter-cube scene), asserting canvas
# pixels plus a clean JS console per phase.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PROFILE="debug"
VERIFY=0
OUT="$ROOT/dist-web"
while [ $# -gt 0 ]; do
  case "$1" in
    --release) PROFILE="release" ;;
    --verify) VERIFY=1 ;;
    --out) OUT="${2:?--out needs a directory}"; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

# --- wasm-bindgen CLI (must match the pinned crate =0.2.130) ---
# Lookup order: PATH, $WASM_BINDGEN_ROOT/bin, the G11 probe scratch
# root, then install into ${WASM_TOOLS_ROOT:-/tmp/opencode/wasm-tools}
# (probed install time ~54 s, well inside any reasonable timebox;
# no apt/pip/sudo involved — cargo install only).
find_bindgen() {
  if command -v wasm-bindgen >/dev/null 2>&1; then
    command -v wasm-bindgen
  elif [ -n "${WASM_BINDGEN_ROOT:-}" ] && [ -x "$WASM_BINDGEN_ROOT/bin/wasm-bindgen" ]; then
    echo "$WASM_BINDGEN_ROOT/bin/wasm-bindgen"
  elif [ -x /tmp/opencode/web-probe/cli-root/bin/wasm-bindgen ]; then
    echo "/tmp/opencode/web-probe/cli-root/bin/wasm-bindgen"
  else
    return 1
  fi
}
if ! BINDGEN="$(find_bindgen)"; then
  TOOLS_ROOT="${WASM_TOOLS_ROOT:-/tmp/opencode/wasm-tools}"
  echo "build_web: wasm-bindgen CLI not found; installing wasm-bindgen-cli =0.2.130 into $TOOLS_ROOT ..."
  cargo install wasm-bindgen-cli --version '=0.2.130' --locked --root "$TOOLS_ROOT"
  BINDGEN="$TOOLS_ROOT/bin/wasm-bindgen"
fi
BINDGEN_VERSION="$("$BINDGEN" --version)"
echo "build_web: using $BINDGEN ($BINDGEN_VERSION)"
case "$BINDGEN_VERSION" in
  *0.2.130*) ;;
  *) echo "build_web: ERROR: wasm-bindgen CLI must be 0.2.130 to match the pinned crate, got: $BINDGEN_VERSION" >&2; exit 1 ;;
esac

# --- cargo build (cdylib) ---
CARGO_FLAGS=(-p dabi_runtime --target wasm32-unknown-unknown --locked)
if [ "$PROFILE" = "release" ]; then
  CARGO_FLAGS+=(--release)
fi
echo "build_web: cargo build ${CARGO_FLAGS[*]}"
cargo build "${CARGO_FLAGS[@]}"

WASM_BIN="$ROOT/target/wasm32-unknown-unknown/$PROFILE/dabi_runtime.wasm"
[ -f "$WASM_BIN" ] || { echo "build_web: ERROR: expected artifact missing: $WASM_BIN" >&2; exit 1; }

# --- wasm-bindgen glue + shell ---
mkdir -p "$OUT/pkg"
"$BINDGEN" --target web --out-dir "$OUT/pkg" --out-name dabi_runtime "$WASM_BIN"
cp "$ROOT/tools/web-shell/index.html" "$OUT/index.html"
echo "build_web: bundle written to $OUT (index.html + pkg/)"

# --- optional headless verification ---
if [ "$VERIFY" -eq 1 ]; then
  PORT="${DABI_WEB_PORT:-8793}"
  # Demo pak for the fetch phase: reuse the prebuilt export-demo
  # bundle when present, else scaffold + export a fresh starter
  # project with dabi_cli (new + export --target desktop).
  PAK_SRC="/tmp/opencode/export_demo_proj/dist/assets.dabipak"
  GEN_TMP=""
  if [ -f "$PAK_SRC" ]; then
    echo "build_web: using prebuilt demo pak $PAK_SRC"
  else
    echo "build_web: no prebuilt demo pak; generating one via dabi_cli new+export ..."
    GEN_TMP="$(mktemp -d)"
    cargo run -q -p dabi_cli --locked -- new "$GEN_TMP/proj"
    cargo run -q -p dabi_cli --locked -- export "$GEN_TMP/proj" --target desktop --out "$GEN_TMP/out"
    PAK_SRC="$GEN_TMP/out/assets.dabipak"
  fi
  cp "$PAK_SRC" "$OUT/scene.dabipak"
  echo "build_web: demo pak copied $PAK_SRC -> $OUT/scene.dabipak"
  if [ -n "$GEN_TMP" ]; then rm -rf "$GEN_TMP"; fi
  [ -f "$OUT/scene.dabipak" ] || { echo "build_web: ERROR: demo pak missing at $OUT/scene.dabipak" >&2; exit 1; }

  echo "build_web: serving $OUT on http://127.0.0.1:$PORT/ (headless Chromium verify)"
  python3 -m http.server "$PORT" --directory "$OUT" >/dev/null 2>&1 &
  SERVER_PID=$!
  trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
  sleep 1
  # Headless SwiftShader GPU init is intermittently flaky (observed
  # ~1 in 7 runs: black canvas with "No available adapters" while
  # the identical binary passes on retry) — allow up to 3 fresh
  # browser attempts per phase; every attempt's stats are printed.
  # Pixel gates (clear = sRGB (63,97,153) from linear (0.05,0.12,0.32)):
  #   embedded (red Box.glb demo, slice 1 pinned): clear >30%,
  #     non-clear >5%, red_px >1000.
  #   pak (starter CUBE, material None -> white lambert grays),
  #     pinned to the measured first green run (2026-12-11):
  #     clear 32.28%, non-clear 67.72%, distinct_colors=20, red_px=0
  #     -> gate: clear >30%, non-clear >30%, distinct >=15, red <1000
  #     (red <1000 proves the render is NOT the embedded red-box
  #     fallback, i.e. the fetched pak really loaded).
  # Console gate: Chromium stderr is captured with
  # --enable-logging=stderr; any Uncaught/TypeError/panic line
  # fails the attempt (our wasm path logs failures via
  # console.error, and the panic hook includes "panic").
  verify_phase() {
    local label="$1" url_path="$2" shot="$3" mode="$4"
    local err_log="$OUT/chromium-$label.err"
    for attempt in 1 2 3; do
      echo "build_web: verify[$label] attempt $attempt/3 url=http://127.0.0.1:$PORT$url_path"
      rm -f "$shot"
      chromium --headless=new --enable-logging=stderr --v=0 \
        --use-angle=swiftshader --enable-unsafe-swiftshader --no-sandbox \
        --screenshot="$shot" --window-size=800,600 --virtual-time-budget=15000 \
        "http://127.0.0.1:$PORT$url_path" 2>"$err_log" || true
      if grep -E "Uncaught|TypeError|panic" "$err_log" > "$OUT/console-errors-$label.txt" \
         && [ -s "$OUT/console-errors-$label.txt" ]; then
        echo "build_web: verify[$label] attempt $attempt FAIL: JS/console errors:"
        cat "$OUT/console-errors-$label.txt"
        continue
      fi
      [ -f "$shot" ] || { echo "build_web: verify[$label] attempt $attempt FAIL: no screenshot (see $err_log)"; continue; }
      if python3 - "$shot" "$mode" <<'PY'
import sys
from PIL import Image

path, mode = sys.argv[1], sys.argv[2]
img = Image.open(path).convert("RGB")
w, h = img.size
px = img.load()
clear = (63, 97, 153)
tol = 8
total = clear_px = red_px = 0
colors = set()
for y in range(h):
    for x in range(w):
        r, g, b = px[x, y]
        colors.add((r, g, b))
        total += 1
        if abs(r - clear[0]) <= tol and abs(g - clear[1]) <= tol and abs(b - clear[2]) <= tol:
            clear_px += 1
        elif r > 120 and r > g + 40 and r > b + 40:
            red_px += 1
clear_pct = 100.0 * clear_px / total
non_clear_pct = 100.0 - clear_pct
distinct = len(colors)
print(f"verify[{mode}] screenshot={path} size={w}x{h} total_px={total}")
print(f"verify[{mode}] clear_px={clear_px} ({clear_pct:.2f}%) red_px={red_px} non_clear_pct={non_clear_pct:.2f}% distinct_colors={distinct}")
if mode == "embedded":
    ok = clear_pct > 30.0 and non_clear_pct > 5.0 and red_px > 1000
else:  # pak: white/gray starter cube; red<1000 excludes embedded fallback
    ok = clear_pct > 30.0 and non_clear_pct > 30.0 and distinct >= 15 and red_px < 1000
print("VERIFY PASS" if ok else "VERIFY FAIL")
sys.exit(0 if ok else 1)
PY
      then
        return 0
      fi
    done
    return 1
  }

  PHASE_FAILURES=0
  verify_phase embedded "/" "$OUT/shot-embedded.png" embedded || PHASE_FAILURES=$((PHASE_FAILURES + 1))
  verify_phase pak "/?scene=scene.dabipak" "$OUT/shot-pak.png" pak || PHASE_FAILURES=$((PHASE_FAILURES + 1))
  kill "$SERVER_PID" 2>/dev/null || true
  trap - EXIT
  if [ "$PHASE_FAILURES" -ne 0 ]; then
    echo "build_web: FAIL: $PHASE_FAILURES verify phase(s) failed on all attempts (see stats above)" >&2
    exit 1
  fi
  echo "build_web: both verify phases PASS (embedded + pak fetch)"
  echo "build_web: done"
  exit 0
fi


echo "build_web: done"
