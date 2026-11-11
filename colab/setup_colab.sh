#!/usr/bin/env bash
# Colab / Kaggle runtime for the CAM++ distillation (docs/COLAB_DISTILL.md),
# driven by Claude Code. Idempotent: rerun after every reconnect.
#
# Env in (the notebook sets them from the secrets):
#   DISTILL_DIR   persistent dir (Google Drive / Kaggle working), default /content/drive/MyDrive/campplus-distill
#   DATA_ROOT     fast local disk for the training audio, default /content/data
#   ANTHROPIC_API_KEY | CLAUDE_CODE_OAUTH_TOKEN   Claude auth (one of them)
#   GITHUB_TOKEN  push the result report; HF_TOKEN  ReazonSpeech (gated) and JVS mirror
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DISTILL_DIR="${DISTILL_DIR:-/content/drive/MyDrive/campplus-distill}"
DATA_ROOT="${DATA_ROOT:-/content/data}"
mkdir -p "$DISTILL_DIR"/{runs,cache_distill,cache_eval,claude-home,data} "$DATA_ROOT"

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

# Conversation history (claude --continue) survives runtime resets.
if [[ ! -L "$HOME/.claude" ]]; then
  if [[ -d "$HOME/.claude" ]]; then cp -rn "$HOME/.claude/." "$DISTILL_DIR/claude-home/" || true; rm -rf "$HOME/.claude"; fi
  ln -s "$DISTILL_DIR/claude-home" "$HOME/.claude"
fi

echo "== env for terminals (secrets stay on the VM, mode 600, never on Drive)"
ENVF="$HOME/.distill_env"
umask 077
{
  echo "export PATH=\"$HOME/.local/bin:\$PATH\""
  echo "export REPO=\"$ROOT\" DISTILL_DIR=\"$DISTILL_DIR\" DATA_ROOT=\"$DATA_ROOT\""
  # Colab / Kaggle run as root; Claude Code accepts --dangerously-skip-permissions
  # as root only in a declared sandbox. The runtime is a throwaway VM.
  echo "export IS_SANDBOX=1"
  for v in ANTHROPIC_API_KEY CLAUDE_CODE_OAUTH_TOKEN GITHUB_TOKEN HF_TOKEN; do
    [[ -n "${!v:-}" ]] && printf 'export %s=%q\n' "$v" "${!v}"
  done
} > "$ENVF"
umask 022
grep -q distill_env "$HOME/.bashrc" 2>/dev/null || echo "[ -f $ENVF ] && . $ENVF" >> "$HOME/.bashrc"

# git push with GITHUB_TOKEN, without writing the token into .git/config.
git config --global credential.helper '!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f'
git config --global user.name  >/dev/null || git config --global user.name  "colab-distill"
git config --global user.email >/dev/null || git config --global user.email "colab-distill@users.noreply.github.com"

echo "== Python deps (keep the runtime's CUDA torch; CURSOR_DISTILL.md §1 without the venv)"
grep -v '^torch' "$ROOT/scripts/distill/requirements.txt" > /tmp/distill-req.txt
python -m pip install -q -r /tmp/distill-req.txt huggingface_hub "datasets<4"

echo "== persistent dirs: runs/, .cache/distill, .cache/eval live on Drive (models/ is re-fetched, §2)"
link() {  # link <repo-relative path> <persistent dir>
  local src="$ROOT/$1" dst="$2"
  mkdir -p "$(dirname "$src")" "$dst"
  if [[ -d "$src" && ! -L "$src" ]]; then cp -rn "$src/." "$dst/" || true; rm -rf "$src"; fi
  [[ -L "$src" ]] || ln -s "$dst" "$src"
}
link runs "$DISTILL_DIR/runs"
link .cache/distill "$DISTILL_DIR/cache_distill"
link .cache/eval "$DISTILL_DIR/cache_eval"
mkdir -p "$ROOT/runs/logs"

# Claude Code reads CLAUDE.local.md at the repo root (git-ignored): point it at the run book.
cat > "$ROOT/CLAUDE.local.md" <<'MD'
このランタイムは Colab / Kaggle の無料 GPU。作業は CAM++ の蒸留。
docs/COLAB_DISTILL.md（この環境での差分）を先に読み、docs/CURSOR_DISTILL.md の手順に従う。
環境変数は `source ~/.distill_env`（REPO, DISTILL_DIR, DATA_ROOT）。
MD

echo "== training audio cache"
bash "$ROOT/colab/reazon_cache.sh" restore || true

echo "== machine"
nproc; free -g | head -2; df -h "$DATA_ROOT" | tail -1
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
PY
if [[ -z "${ANTHROPIC_API_KEY:-}${CLAUDE_CODE_OAUTH_TOKEN:-}" ]]; then
  echo "WARN: no ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN; run 'claude' in a terminal and log in" >&2
fi
echo "OK. Terminal: source ~/.distill_env && cd \$REPO && tmux new -A -s claude && claude"
