#!/usr/bin/env bash
# Build + package a debug-signed Dabi runtime APK (manual aapt2 path —
# this host has no gradle/sdkmanager/bundletool; see
# docs/research/android-apk-slice.md).
#
# Usage:
#   tools/build_android_apk.sh [arm64|x86_64|all]     (default: all)
#
# Env overrides:
#   ANDROID_SDK_HOME / ANDROID_HOME  SDK root (default: $HOME/Android/Sdk)
#   ANDROID_NDK_HOME  NDK root   (default: newest dir under <sdk>/ndk)
#   API_LEVEL         min/target table API (default: 28; clang wrapper
#                     suffix AND manifest minSdkVersion)
#   TARGET_SDK        manifest targetSdkVersion (default: 34)
#   PROFILE           cargo profile (default: debug; use release for
#                     smaller/slower builds)
#   OUT_DIR           artifact root (default: /tmp/opencode/android-apk,
#                     so script runs never pollute the repo tree)
#   KEYSTORE          signing keystore (default: ~/.android/debug.keystore;
#                     created with keytool if missing)
#   KEYSTORE_PASS     keystore/key password (default: android)
#
# Per ABI: cargo build (NDK CC/CXX/AR + linker env, G7 recipe) ->
# llvm-strip a copy -> javac/d8 stub dex (API 37 scanner rejects
# dex-less APKs) -> manifest -> aapt2 link -> add libs (python3
# zipfile; host has no `zip`) -> zipalign -> apksigner sign+verify.
# Outputs: $OUT_DIR/dabi-runtime-<abi>-debug.apk and a build log line
# per step on stdout. Nothing is written into the source tree.
set -euo pipefail

ABI_ARG="${1:-all}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_HOME="${ANDROID_SDK_HOME:-${ANDROID_HOME:-$HOME/Android/Sdk}}"
NDK_HOME="${ANDROID_NDK_HOME:-}"
if [ -z "$NDK_HOME" ]; then
  NDK_HOME="$(ls -d "$SDK_HOME"/ndk/*/ 2>/dev/null | sort -V | tail -1)"
  NDK_HOME="${NDK_HOME%/}"
fi
API_LEVEL="${API_LEVEL:-28}"
TARGET_SDK="${TARGET_SDK:-34}"
PROFILE="${PROFILE:-debug}"
OUT_DIR="${OUT_DIR:-/tmp/opencode/android-apk}"
KEYSTORE="${KEYSTORE:-$HOME/.android/debug.keystore}"
KEYSTORE_PASS="${KEYSTORE_PASS:-android}"
LIB_NAME="dabi_runtime"
PACKAGE="io.dabi.runtime"

LLVM_BIN="$NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
BUILD_TOOLS="$(ls -d "$SDK_HOME"/build-tools/*/ | sort -V | tail -1)"
PLATFORM_JAR="$SDK_HOME/platforms/android-$TARGET_SDK/android.jar"
for tool in "$LLVM_BIN/aarch64-linux-android${API_LEVEL}-clang" \
            "$PLATFORM_JAR" "$BUILD_TOOLS/aapt2" "$BUILD_TOOLS/zipalign" \
            "$BUILD_TOOLS/d8" "$BUILD_TOOLS/apksigner"; do
  [ -e "$tool" ] || { echo "missing prerequisite: $tool" >&2; exit 1; }
done
# Debug keystore: create with keytool (JDK) if missing — debug signing
# only, never a release key silently (see android-apk-slice.md).
if [ ! -e "$KEYSTORE" ]; then
  mkdir -p "$(dirname "$KEYSTORE")"
  keytool -genkeypair -v -keystore "$KEYSTORE" -storepass "$KEYSTORE_PASS" \
    -keypass "$KEYSTORE_PASS" -alias androiddebugkey -keyalg RSA -keysize 2048 \
    -validity 10000 -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
  echo "created debug keystore: $KEYSTORE"
fi

case "$ABI_ARG" in
  arm64)   ABIS=("arm64-v8a:aarch64-linux-android") ;;
  x86_64)  ABIS=("x86_64:x86_64-linux-android") ;;
  all)     ABIS=("arm64-v8a:aarch64-linux-android" "x86_64:x86_64-linux-android") ;;
  *) echo "usage: $0 [arm64|x86_64|all]" >&2; exit 2 ;;
esac

mkdir -p "$OUT_DIR"

build_one() {
  local abi_dir="$1" triple="$2"
  local clang_prefix="$triple${API_LEVEL}"
  local linker="$LLVM_BIN/${clang_prefix}-clang"
  local env_prefix="${triple//-/_}"
  echo "== [$abi_dir] cargo build -p dabi_runtime --lib --target $triple (profile=$PROFILE, API=$API_LEVEL) =="
  [ -e "$linker" ] || { echo "missing NDK clang: $linker" >&2; return 1; }
  if ! rustup target list --installed | grep -qx "$triple"; then
    echo "rust target $triple not installed; installing via rustup..."
    rustup target add "$triple"
  fi
  # G7 recipe (docs/research/android-target-probe.md §3-4): cc-crate
  # env for the C/C++ deps (ufbx) + NDK clang as the rustc linker.
  # The CARGO_TARGET_*_LINKER env is the per-invocation equivalent of
  # a .cargo/config.toml entry — no absolute paths committed to repo.
  env \
    "CC_${env_prefix}=$linker" \
    "CXX_${env_prefix}=$LLVM_BIN/${clang_prefix}-clang++" \
    "AR_${env_prefix}=$LLVM_BIN/llvm-ar" \
    "CARGO_TARGET_$(echo "$triple" | tr 'a-z-' 'A-Z_')_LINKER=$linker" \
    cargo build -p dabi_runtime --lib --target "$triple" --profile "$PROFILE" \
      --manifest-path "$REPO_ROOT/Cargo.toml"

  local so_src="$REPO_ROOT/target/$triple/$PROFILE/lib${LIB_NAME}.so"
  [ -f "$so_src" ] || { echo "missing build output: $so_src" >&2; return 1; }
  local stage="$OUT_DIR/$abi_dir"
  rm -rf "$stage"
  mkdir -p "$stage/gen" "$stage/lib/$abi_dir"
  # Strip a copy for the APK (dev-profile unstripped .so is ~170 MB);
  # the build-tree original keeps its symbols.
  cp "$so_src" "$stage/lib/$abi_dir/lib${LIB_NAME}.so"
  "$LLVM_BIN/llvm-strip" --strip-unneeded "$stage/lib/$abi_dir/lib${LIB_NAME}.so"
  cp "$NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/$triple/libc++_shared.so" \
     "$stage/lib/$abi_dir/libc++_shared.so"

  # A dex-less APK is rejected by the modern package scanner
  # ("INSTALL_FAILED_INVALID_APK ... code is missing", observed on
  # the API 37 emulator 2026-12-11 — a classes.dex is required even
  # for NativeActivity apps). The dex holds only this empty
  # NativeActivity subclass, which the manifest declares as the
  # launch activity; all behaviour is in libdabi_runtime.so.
  echo "== [$abi_dir] javac + d8 stub dex =="
  mkdir -p "$stage/gen/java/io/dabi/runtime" "$stage/dex"
  cat > "$stage/gen/java/io/dabi/runtime/DabiNativeActivity.java" <<'JAVA'
package io.dabi.runtime;

/** Empty NativeActivity subclass: presence satisfies the package
 *  scanner's code requirement; the glue in libdabi_runtime.so
 *  drives everything. */
public class DabiNativeActivity extends android.app.NativeActivity {
}
JAVA
  javac --release 8 -cp "$PLATFORM_JAR" \
    -d "$stage/dex/classes" \
    "$stage/gen/java/io/dabi/runtime/DabiNativeActivity.java"
  "$BUILD_TOOLS/d8" --min-api "$API_LEVEL" --output "$stage/dex" \
    "$stage"/dex/classes/io/dabi/runtime/DabiNativeActivity.class

  cat > "$stage/gen/AndroidManifest.xml" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="$PACKAGE"
    android:versionCode="1" android:versionName="0.1.0">
    <uses-sdk android:minSdkVersion="$API_LEVEL" android:targetSdkVersion="$TARGET_SDK" />
    <application android:label="Dabi Runtime" android:extractNativeLibs="true">
        <activity android:name="io.dabi.runtime.DabiNativeActivity"
            android:exported="true"
            android:configChanges="orientation|screenSize|screenLayout|keyboardHidden">
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
            </intent-filter>
            <meta-data android:name="android.app.lib_name" android:value="$LIB_NAME" />
        </activity>
    </application>
</manifest>
EOF

  echo "== [$abi_dir] aapt2 link + zip libs =="
  "$BUILD_TOOLS/aapt2" link \
    -o "$stage/base.apk" \
    -I "$PLATFORM_JAR" \
    --manifest "$stage/gen/AndroidManifest.xml" \
    --min-sdk-version "$API_LEVEL" \
    --target-sdk-version "$TARGET_SDK"
  python3 - "$stage/base.apk" "$stage/lib/$abi_dir" "$abi_dir" "$stage/dex/classes.dex" <<'PY'
import sys, zipfile
apk, libdir, abi, dex = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
with zipfile.ZipFile(apk, "a", zipfile.ZIP_DEFLATED) as z:
    for name in ("libdabi_runtime.so", "libc++_shared.so"):
        z.write(f"{libdir}/{name}", f"lib/{abi}/{name}")
    z.write(dex, "classes.dex")
PY

  echo "== [$abi_dir] zipalign + apksigner sign/verify =="
  local signed="$OUT_DIR/dabi-runtime-${abi_dir}-debug.apk"
  "$BUILD_TOOLS/zipalign" -f -p 4 "$stage/base.apk" "$stage/aligned.apk"
  "$BUILD_TOOLS/apksigner" sign \
    --ks "$KEYSTORE" --ks-pass "pass:$KEYSTORE_PASS" \
    --key-pass "pass:$KEYSTORE_PASS" \
    --out "$signed" "$stage/aligned.apk"
  "$BUILD_TOOLS/apksigner" verify --verbose "$signed"
  echo "== [$abi_dir] signed APK: $signed ($(stat -c%s "$signed") bytes) sha256=$(sha256sum "$signed" | cut -d' ' -f1) =="
}

for entry in "${ABIS[@]}"; do
  build_one "${entry%%:*}" "${entry##*:}"
done
echo "done: APKs in $OUT_DIR"
