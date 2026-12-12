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
# runs THREE headless phases (3 attempts each): embedded demo ("/"),
# a REAL desktop-cooked pak ("/?scene=scene.dabipak", starter cube),
# and a terrain pak ("/?scene=terrain.dabipak", terrain-only scene
# cooked by dabi export), asserting canvas pixels + clean console.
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
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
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
  # Chromium discovery: a bare `chromium` was the previous slice's
  # only lookup; accept the common binary names (or $CHROMIUM_BIN)
  # and fail BLOCKED — never a silent skip — when none exists.
  CHROMIUM_BIN="${CHROMIUM_BIN:-}"
  if [ -z "$CHROMIUM_BIN" ]; then
    for cand in chromium chromium-browser google-chrome; do
      if command -v "$cand" >/dev/null 2>&1; then
        CHROMIUM_BIN="$(command -v "$cand")"
        break
      fi
    done
  fi
  if [ -z "$CHROMIUM_BIN" ] || [ ! -x "$CHROMIUM_BIN" ]; then
    echo "build_web: BLOCKED: chromium unavailable (looked for chromium, chromium-browser, google-chrome on PATH; set CHROMIUM_BIN to override)" >&2
    exit 1
  fi
  echo "build_web: verify using Chromium: $CHROMIUM_BIN ($("$CHROMIUM_BIN" --version 2>/dev/null | head -n 1))"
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

  # Terrain pak for the third phase: scaffold a project, replace its
  # start scene with a terrain-only SceneFile envelope (TerrainSpec
  # defaults + the runtime terrain-demo base color; mirrors the
  # terrain-only shape in crates/dabi_runtime/tests/terrain_scene.rs
  # and dabi_scene_types::TerrainSpec::default), then cook it with
  # `dabi export --target desktop` exactly like the demo pak above.
  # The exported payload is probed for the "terrain" key below: the
  # web loader expands TerrainSpec when present
  # (load_scene_from_pak -> loaded_from_scene_file), but if the
  # export writer drops it this phase must FAIL loudly after the
  # render attempts — never paper over a broken user path by
  # hand-packing a pak the user's export cannot produce.
  TERRAIN_TMP="$(mktemp -d)"
  if ! cargo run -q -p dabi_cli --locked -- new "$TERRAIN_TMP/proj" >/dev/null; then
    echo "build_web: FAIL: terrain fixture scaffold (dabi new) failed" >&2
    rm -rf "$TERRAIN_TMP"
    exit 1
  fi
  python3 - "$TERRAIN_TMP/proj/scenes/main.dabiscene" <<'PY'
import json, sys
fixture = {
    "format_version": 1,
    "scene": {"name": "web_terrain", "nodes": [], "meshes": [], "materials": []},
    "terrain": {
        "size": 32.0, "resolution": 32, "seed": 1, "octaves": 4,
        "base_height": 0.0, "amplitude": 4.0, "base_color": [0.4, 0.8, 0.3, 1.0],
    },
}
with open(sys.argv[1], "w") as fh:
    json.dump(fixture, fh, indent=2)
    fh.write("\n")
print(f"build_web: terrain fixture -> {sys.argv[1]}")
PY
  if ! cargo run -q -p dabi_cli --locked -- export "$TERRAIN_TMP/proj" --target desktop --out "$TERRAIN_TMP/out" >/dev/null; then
    echo "build_web: FAIL: terrain pak build (dabi export) failed" >&2
    rm -rf "$TERRAIN_TMP"
    exit 1
  fi
  [ -f "$TERRAIN_TMP/out/assets.dabipak" ] || { echo "build_web: FAIL: terrain pak missing at $TERRAIN_TMP/out/assets.dabipak after dabi export" >&2; rm -rf "$TERRAIN_TMP"; exit 1; }
  cp "$TERRAIN_TMP/out/assets.dabipak" "$OUT/terrain.dabipak"
  echo "build_web: terrain pak copied $TERRAIN_TMP/out/assets.dabipak -> $OUT/terrain.dabipak"
  rm -rf "$TERRAIN_TMP"

  # Preserved-terrain probe: unpack the exported pak (v1 index layout
  # per crates/dabi_assets/src/pack.rs, SHA-256 verified per entry)
  # and require a SceneFile payload carrying "terrain". Deterministic
  # — no Chromium retry can fix a dropped spec — so check once here;
  # the render phase below still runs for pixel/console evidence.
  TERRAIN_PRESERVED=0
  if python3 - "$OUT/terrain.dabipak" <<'PY'
import hashlib, json, struct, sys
data = open(sys.argv[1], "rb").read()
if data[:8] != b"DABIPAK\0":
    print("build_web: terrain probe: bad pak magic", file=sys.stderr)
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
        print(f"build_web: terrain probe: scene payload meshes={len(obj['scene'].get('meshes', []))} terrain_present={found}")
sys.exit(0 if found else 1)
PY
  then
    TERRAIN_PRESERVED=1
  else
    TERRAIN_PRESERVED=0
    echo "build_web: terrain probe: exported pak scene payload has NO terrain spec (phase will FAIL below)" >&2
  fi

  echo "build_web: serving $OUT on http://127.0.0.1:$PORT/ (headless Chromium verify)"
  python3 -m http.server "$PORT" --directory "$OUT" >/dev/null 2>&1 &
  SERVER_PID=$!
  trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
  # Fail loudly if the server never comes up (a fixed sleep hid this).
  SERVER_OK=0
  for _try in 1 2 3 4 5 6 7 8 9 10; do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/', timeout=2)" >/dev/null 2>&1; then
      SERVER_OK=1
      break
    fi
    sleep 0.5
  done
  if [ "$SERVER_OK" -ne 1 ]; then
    echo "build_web: FAIL: HTTP server did not start on http://127.0.0.1:$PORT/ (serving $OUT)" >&2
    exit 1
  fi
  echo "build_web: server up on http://127.0.0.1:$PORT/"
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
  #   terrain (terrain-only scene, spec base_color [0.4,0.8,0.3]),
  #     pinned to the measured 2026-12-12 handwritten-pack probe
  #     (the same payload the web loader expands via
  #     loaded_from_scene_file): clear 78.36%, non-clear 21.64%
  #     (native terrain demo: 16137/65536 = 24.62% at 256x256),
  #     pale-green 63852 px, red_px=0
  #     -> gate: clear >30%, 2% < non-clear <50%, pale-green >1000,
  #     red <1000, plus the browser console line
  #     "loaded terrain.dabipak". Pale-green = g>r+5, g>=b, g>80:
  #     lit terrain washes toward pale green-white under the
  #     SwiftShader PBR path (a saturated-green threshold measured
  #     only ~200 px — do not tighten without re-pinning against a
  #     fresh probe run). Non-clear <50% excludes the starter-cube /
  #     embedded renders (both >67% non-clear); >2% is the mandated
  #     floor sanity bound vs the native 24.62% reference.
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
      "$CHROMIUM_BIN" --headless=new --enable-logging=stderr --v=0 \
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
total = clear_px = red_px = pale_green_px = 0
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
        if g > 80 and g > r + 5 and g >= b:
            pale_green_px += 1
clear_pct = 100.0 * clear_px / total
non_clear_pct = 100.0 - clear_pct
distinct = len(colors)
print(f"verify[{mode}] screenshot={path} size={w}x{h} total_px={total}")
print(f"verify[{mode}] clear_px={clear_px} ({clear_pct:.2f}%) red_px={red_px} pale_green_px={pale_green_px} non_clear_px={total - clear_px} non_clear_pct={non_clear_pct:.2f}% distinct_colors={distinct}")
if mode == "embedded":
    ok = clear_pct > 30.0 and non_clear_pct > 5.0 and red_px > 1000
elif mode == "terrain":
    # Terrain ground plane (pale green under SwiftShader PBR);
    # red<1000 excludes the embedded red-box fallback.
    ok = clear_pct > 30.0 and 2.0 < non_clear_pct < 50.0 and pale_green_px > 1000 and red_px < 1000
else:  # pak: white/gray starter cube; red<1000 excludes embedded fallback
    ok = clear_pct > 30.0 and non_clear_pct > 30.0 and distinct >= 15 and red_px < 1000
print("VERIFY PASS" if ok else "VERIFY FAIL")
sys.exit(0 if ok else 1)
PY
      then
        # Terrain additionally requires proof the pak fetch+load
        # really succeeded in the browser (the wasm entry logs
        # "loaded <url> (N meshes)" only on a successful load; a
        # failed load logs "failed to load scene: ..." and renders
        # the embedded fallback, whose red pixels the pixel gate
        # also rejects — belt and braces, either catches it).
        if [ "$mode" = "terrain" ] && ! grep -q "loaded terrain.dabipak" "$err_log"; then
          echo "build_web: verify[$label] attempt $attempt FAIL: pixels passed but browser console lacks 'loaded terrain.dabipak' (pak fetch/load did not succeed)"
          grep -E "fetching scene pak|loaded terrain|failed to load scene" "$err_log" || true
          continue
        fi
        return 0
      fi
      if [ "$mode" = "terrain" ]; then
        echo "build_web: verify[$label] attempt $attempt pixel gate FAIL; browser scene-load console lines:"
        grep -E "fetching scene pak|loaded terrain|failed to load scene" "$err_log" || echo "build_web:   (no scene-load console lines in $err_log)"
      fi
    done
    return 1
  }

  # --- WebGPU probe (INFORMATIONAL ONLY, ADR-0013 addendum 2026-12-12) ---
  # Capability probe (independent of the runtime): loads a tiny page
  # that resolves navigator.gpu.requestAdapter() and reports adapter
  # presence + adapter.info via #result/console. Findings on this host
  # (Chromium 158.0.8127.88): adapter=null under default headless flags,
  # but PRESENT (SwiftShader: vendor=google architecture=swiftshader,
  # device=0xc0de description="SwiftShader_Device_(Subzero)" with the
  # developer-features flag) under --enable-unsafe-webgpu. Presence is
  # NOT a render claim: the real runtime under those flags produced a
  # black canvas (0 clear/red px, 2026-12-12 probe), and even a raw
  # WebGPU canvas clear fails headless (swapchain SharedImage backing:
  # "OperationError: A valid external Instance reference no longer
  # exists"). This section therefore NEVER affects the exit status.
  # Flip to a hard gate ONLY when BOTH (a) this probe shows
  # adapter=present AND (b) a WebGPU-flagged embedded render phase
  # passes the same pixel gates as verify_phase above (backend
  # actually WebGPU, not merely an adapter existing).
  WEBGPU_PROBE_FLAGS=(--enable-unsafe-webgpu --enable-webgpu-developer-features)
  webgpu_probe() {
    local probe_dir="$OUT/webgpu-probe"
    local dump="$OUT/webgpu-probe-dom.txt"
    local err_log="$OUT/chromium-webgpu-probe.err"
    mkdir -p "$probe_dir"
    cat > "$probe_dir/probe.html" <<'HTML'
<!doctype html>
<html><head><meta charset="utf-8"><title>WEBGPU_PROBE_PENDING</title></head>
<body><pre id="result">WEBGPU_PROBE_PENDING</pre>
<script>
(async () => {
  const parts = [];
  const finish = () => {
    const text = "WEBGPU_PROBE_RESULT " + parts.join(" ");
    console.log(text);
    document.getElementById("result").textContent = text;
    document.title = text.slice(0, 200);
  };
  try {
    parts.push("hasNavigatorGpu=" + (!!navigator.gpu));
    if (!navigator.gpu) {
      parts.push("adapter=null");
      finish(); return;
    }
    const adapter = await navigator.gpu.requestAdapter();
    parts.push("adapter=" + (adapter ? "present" : "null"));
    if (adapter) {
      let info = null;
      try {
        if (adapter.info) info = adapter.info;
        else if (adapter.requestAdapterInfo) info = await adapter.requestAdapterInfo();
      } catch (e) { parts.push("adapterInfoError=" + String(e && e.message || e).replace(/\s+/g, "_")); }
      if (info) {
        parts.push("adapterInfo=" + JSON.stringify({
          vendor: info.vendor || null,
          architecture: info.architecture || null,
          device: info.device || null,
          description: info.description || null,
        }).replace(/\s+/g, "_"));
      }
    }
  } catch (e) {
    parts.push("adapter=error");
    parts.push("requestAdapterError=" + String((e && e.name || "") + ":" + (e && e.message || e)).replace(/\s+/g, "_"));
  }
  finish();
})();
</script>
</body></html>
HTML
    # Bounded run (timeout + virtual-time budget), mirroring the
    # verify_phase headless invocation style but --dump-dom instead of
    # --screenshot and the probe flags instead of SwiftShader-WebGL ones.
    timeout 30 "$CHROMIUM_BIN" --headless=new --enable-logging=stderr --v=0 \
      --no-sandbox "${WEBGPU_PROBE_FLAGS[@]}" \
      --dump-dom --virtual-time-budget=15000 --window-size=800,600 \
      "http://127.0.0.1:$PORT/webgpu-probe/probe.html" >"$dump" 2>"$err_log" || true
    local parsed adapter info
    parsed="$(python3 - "$dump" "$err_log" <<'PY' 2>/dev/null || true
import re, sys
dump = open(sys.argv[1], errors="replace").read()
err = open(sys.argv[2], errors="replace").read()
adapter, info = "unknown", ""
m = re.search(r'<pre id="result">(.*?)</pre>', dump, re.S)
text = m.group(1) if m else ""
if "WEBGPU_PROBE_PENDING" in text and "adapter=" not in text:
    # dump landed before the async requestAdapter resolved; the
    # console line in the err log may still carry the result.
    cm = re.findall(r'WEBGPU_PROBE_RESULT [^\n"]*', err)
    text = cm[-1] if cm else text
if "adapter=present" in text or "adapter=present" in err and "WEBGPU_PROBE_RESULT" in err:
    adapter = "present"
elif "adapter=null" in text:
    adapter = "null"
elif "adapter=error" in text:
    adapter = "error"
im = re.search(r'adapterInfo=(\{.*?\})(?:\s|$)', text)
if im:
    info = im.group(1)
print(adapter)
print(info)
PY
)"
    adapter="$(printf '%s\n' "$parsed" | sed -n '1p')"
    [ -n "$adapter" ] || adapter="unknown"
    info="$(printf '%s\n' "$parsed" | sed -n '2p')"
    echo "build_web: webgpu_probe: adapter=$adapter flags=\"${WEBGPU_PROBE_FLAGS[*]}\""
    if [ -n "$info" ]; then
      echo "build_web: webgpu_probe: adapterInfo=$info"
    fi
    if grep -qiE "unknown (switch|flag)|unrecognized (switch|flag)" "$err_log" 2>/dev/null; then
      echo "build_web: webgpu_probe: chromium reported an unknown/unrecognized flag (see $err_log)"
    fi
    rm -rf "$probe_dir" "$dump"
    return 0
  }

  PHASE_FAILURES=0
  verify_phase embedded "/" "$OUT/shot-embedded.png" embedded || PHASE_FAILURES=$((PHASE_FAILURES + 1))
  verify_phase pak "/?scene=scene.dabipak" "$OUT/shot-pak.png" pak || PHASE_FAILURES=$((PHASE_FAILURES + 1))
  verify_phase terrain "/?scene=terrain.dabipak" "$OUT/shot-terrain.png" terrain || PHASE_FAILURES=$((PHASE_FAILURES + 1))
  if [ "$TERRAIN_PRESERVED" -ne 1 ]; then
    echo "build_web: verify[terrain-pak] FAIL: exported terrain pak carries no TerrainSpec — dabi export drops it (crates/dabi_cli/src/lib.rs:2117 load_scene + :2166 scene_to_json; crates/dabi_scene/src/lib.rs:117-120,251-253). The web loader itself expands TerrainSpec when present (crates/dabi_runtime/src/lib.rs load_scene_from_pak:700 -> loaded_from_scene_file:3012; 2026-12-12 handwritten-pack probe rendered pale-green terrain headless), so the break is in the export writer, not the browser path. BLOCKED follow-up for lead: run_export_core must load the envelope (dabi_scene::load_scene_file_envelope) and serialize it (dabi_scene::scene_file_to_json). See docs/adr/0013-web-target.md addendum." >&2
    PHASE_FAILURES=$((PHASE_FAILURES + 1))
  fi
  # Probe runs after all three render phases + the terrain-preserved
  # check, while the server is still up; it is informational only and
  # never touches PHASE_FAILURES (see webgpu_probe above).
  webgpu_probe || true
  kill "$SERVER_PID" 2>/dev/null || true
  trap - EXIT
  if [ "$PHASE_FAILURES" -ne 0 ]; then
    echo "build_web: FAIL: $PHASE_FAILURES verify phase(s) failed on all attempts (see stats above)" >&2
    exit 1
  fi
  echo "build_web: all verify phases PASS (embedded + pak fetch + terrain pak)"
  echo "build_web: backend note: headless runs use --use-angle=swiftshader (WebGL2/SwiftShader per ADR-0013 probe; a WebGPU adapter exists headless only under --enable-unsafe-webgpu and the runtime does NOT render through it yet — see webgpu_probe above + ADR-0013 addendum 2026-12-12 — no WebGPU claim)"
  echo "build_web: done"
  exit 0
fi


echo "build_web: done"
