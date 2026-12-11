"""La app se despliega solo con requirements.txt (sin scikit-learn ni LightGBM)."""
import os
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def test_modulos_de_la_app_no_requieren_librerias_de_entrenamiento():
    codigo = (
        "import sys\n"
        "for m in ('sklearn', 'lightgbm'): sys.modules[m] = None\n"  # simula que no están instaladas
        "import cobranzas.segmentacion, cobranzas.estrategias\n"
    )
    r = subprocess.run([sys.executable, "-c", codigo], cwd=RAIZ, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(RAIZ / "src")})
    assert r.returncode == 0, r.stderr
