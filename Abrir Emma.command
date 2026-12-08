#!/bin/zsh
# Dois cliques para abrir a Emma no navegador.
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:$PATH"
pgrep -x ollama >/dev/null || brew services start ollama
# Fecha uma Emma que tenha ficado aberta (ela usa a porta 7860).
pkill -f "python -m emma\.(app|server)" 2>/dev/null && sleep 1
uv run python -m emma.server
