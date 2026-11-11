#!/usr/bin/env bash
# One-time setup of a free Colab / Kaggle runtime for distillation driven by
# Claude Code (docs/COLAB_DISTILL.md). Idempotent: rerun after every reconnect.
#
# Env in (the notebook sets them from Colab secrets):
#   DISTILL_DIR                 persistent dir (Drive), default /content/drive/MyDrive/sherpa-distill
#   ANTHROPIC_API_KEY | CLAUDE_CODE_OAUTH_TOKEN   Claude auth (one of them)
#   GITHUB_TOKEN, HF_TOKEN      optional
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DISTILL_DIR="${DISTILL_DIR:-/content/drive/MyDrive/sherpa-distill}"
mkdir -p "$DISTILL_DIR"/{cache,claude-home,labels,student,gguf}

echo "== system packages"
if command -v apt-get >/dev/null && ! command -v tmux >/dev/null; then
  apt-get -qq update && apt-get -qq install -y tmux >/dev/null
fi

echo "== Claude Code CLI"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v claude >/dev/null; then
  curl -fsSL https://claude.ai/install.sh | bash \
    || { command -v npm >/dev/null && npm install -g @anthropic-ai/claude-code; }
fi
claude --version

# Conversation history (claude --continue / --resume) survives runtime resets.
if [[ ! -L "$HOME/.claude" ]]; then
  if [[ -d "$HOME/.claude" ]]; then cp -rn "$HOME/.claude/." "$DISTILL_DIR/claude-home/" || true; rm -rf "$HOME/.claude"; fi
  ln -s "$DISTILL_DIR/claude-home" "$HOME/.claude"
fi

echo "== env for terminals (secrets stay on the VM, mode 600, never on Drive)"
ENVF="$HOME/.distill_env"
umask 077
{
  echo "export PATH=\"$HOME/.local/bin:\$PATH\""
  echo "export DISTILL_DIR=\"$DISTILL_DIR\""
  echo "export REPO=\"$ROOT\""
  # Colab runs as root; Claude Code allows --dangerously-skip-permissions as
  # root only in a declared sandbox. The runtime is a throwaway VM.
  echo "export IS_SANDBOX=1"
  for v in ANTHROPIC_API_KEY CLAUDE_CODE_OAUTH_TOKEN GITHUB_TOKEN HF_TOKEN; do
    [[ -n "${!v:-}" ]] && printf 'export %s=%q\n' "$v" "${!v}"
  done
} > "$ENVF"
umask 022
grep -q distill_env "$HOME/.bashrc" 2>/dev/null || echo "[ -f $ENVF ] && . $ENVF" >> "$HOME/.bashrc"

# git push with GITHUB_TOKEN without writing the token into .git/config.
git config --global credential.helper '!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f'
git config --global user.name  >/dev/null || git config --global user.name  "colab-distill"
git config --global user.email >/dev/null || git config --global user.email "colab-distill@users.noreply.github.com"

echo "== Python deps"
python -m pip install -q -e "$ROOT/python[llm]" -r "$ROOT/distill/requirements.txt"

echo "== persistent caches"
# .cache (eval dumps, ctxcorr) and models/lfm live on Drive.
for d in .cache models/lfm; do
  tgt="$DISTILL_DIR/cache/${d//\//_}"
  mkdir -p "$tgt" "$(dirname "$ROOT/$d")"
  if [[ -d "$ROOT/$d" && ! -L "$ROOT/$d" ]]; then cp -rn "$ROOT/$d/." "$tgt/" || true; rm -rf "$ROOT/$d"; fi
  [[ -L "$ROOT/$d" ]] || ln -s "$tgt" "$ROOT/$d"
done

if [[ -z "${ANTHROPIC_API_KEY:-}${CLAUDE_CODE_OAUTH_TOKEN:-}" ]]; then
  echo "WARN: no ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN; run 'claude' in a terminal and log in" >&2
fi
python - <<'PY'
import shutil, subprocess
try:
    import torch
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU runtime)")
except Exception as e:
    print("torch:", e)
PY
echo "OK. Terminal: source ~/.distill_env && cd \$REPO && claude"
