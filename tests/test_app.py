from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
PAGINAS = [APP / "paginas" / f for f in
           ["0_cartera.py", "1_segmentos.py", "2_estrategias.py", "3_modelo.py"]]


def test_navegacion_carga_pagina_por_defecto():
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert "Diagnóstico de cartera" in at.title[0].value


@pytest.mark.parametrize("pagina", PAGINAS, ids=lambda p: p.stem)
def test_paginas_cargan(pagina):
    at = AppTest.from_file(str(pagina), default_timeout=60).run()
    assert not at.exception, at.exception
    assert len(at.title) == 1


def test_estrategias_usa_supuestos_editables():
    at = AppTest.from_file(str(PAGINAS[2]), default_timeout=60).run()
    assert any("supuesto" in m.value.lower() for m in [*at.markdown, *at.caption])
