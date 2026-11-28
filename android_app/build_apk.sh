#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$ROOT/.." && pwd)"

if [[ -f "$PROJECT_ROOT/.env.local" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/.env.local"
  set +a
fi

# Auto-detect JDK 17/21 and Android SDK if not explicitly set
if [[ -z "${JAVA_HOME:-}" ]]; then
  for cand in \
    /opt/homebrew/Cellar/openjdk@21/*/libexec/openjdk.jdk/Contents/Home \
    /opt/homebrew/Cellar/openjdk@17/*/libexec/openjdk.jdk/Contents/Home \
    /usr/lib/jvm/java-21-openjdk* \
    /usr/lib/jvm/java-17-openjdk*; do
    if [[ -d "$cand" ]]; then
      export JAVA_HOME="$cand"
      break
    fi
  done
fi
if [[ -n "${JAVA_HOME:-}" ]]; then
  export PATH="$JAVA_HOME/bin:$PATH"
fi

if [[ -z "${ANDROID_HOME:-}" ]]; then
  for sdk in "$HOME/Library/Android/sdk" "/opt/homebrew/share/android-commandlinetools" "$HOME/Android/Sdk"; do
    if [[ -d "$sdk" ]]; then
      export ANDROID_HOME="$sdk"
      break
    fi
  done
fi

GRADLE_BIN="${GRADLE_BIN:-$(command -v gradle 2>/dev/null || true)}"
if [[ -z "$GRADLE_BIN" ]]; then
  GRADLE_BIN="$(find "$HOME/.gradle/wrapper/dists" -name gradle -type f 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "$GRADLE_BIN" ]]; then
  echo "未找到 gradle，请先安装 Gradle 8.x（如 brew install gradle）或设置 GRADLE_BIN。" >&2
  exit 1
fi

EXTRA_ARGS=()
if [[ -n "${PUBLIC_BASE_URL:-}" && "${PUBLIC_RELEASE:-0}" != "1" ]]; then
  EXTRA_ARGS+=("-PdefaultServerUrl=${PUBLIC_BASE_URL}")
fi

cd "$ROOT"
"$GRADLE_BIN" assembleDebug --no-daemon ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} "$@"
mkdir -p "$PROJECT_ROOT/runtime/dist"
cp "$ROOT/app/build/outputs/apk/debug/app-debug.apk" "$PROJECT_ROOT/runtime/dist/cmb-pilot-debug.apk"
ls -lh "$PROJECT_ROOT/runtime/dist/cmb-pilot-debug.apk"
