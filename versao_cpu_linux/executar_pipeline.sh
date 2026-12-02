#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -x "../.venv/bin/python" ]; then
    PYTHON_BIN="../.venv/bin/python"
else
    PYTHON_BIN="python3"
fi

echo "============================================================"
echo " Executando Pipeline de Pesquisa — Versão Linux 100% CPU"
echo " Python: $PYTHON_BIN"
echo " PESQUISA_BASE_DIR: ${PESQUISA_BASE_DIR:-(padrão em config_cpu.py)}"
echo "============================================================"

"$PYTHON_BIN" leitura_dados.py
"$PYTHON_BIN" preprocessamento.py
"$PYTHON_BIN" _svd_metodo_a.py
"$PYTHON_BIN" fase5_atributos_analise.py
"$PYTHON_BIN" fase6_classificacao.py
