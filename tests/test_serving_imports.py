"""Only schemas.py and app.py may import the web framework; MLflow only inside functions."""
import ast
from pathlib import Path

import airbnb_ops.serving as serving_pkg

WEB = {"fastapi", "pydantic", "starlette", "uvicorn"}
HEAVY = {"sqlalchemy", "psycopg2", "airflow"}


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def _all_imports(path: Path) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_only_the_two_web_modules_import_the_web_framework():
    files = sorted(Path(serving_pkg.__file__).parent.glob("*.py"))
    assert len(files) >= 10
    for path in files:
        if path.name in {"schemas.py", "app.py"}:
            continue
        assert not _all_imports(path) & WEB, path.name
        assert not _all_imports(path) & HEAVY, path.name


def test_mlflow_is_never_imported_at_module_level_in_serving():
    for path in sorted(Path(serving_pkg.__file__).parent.glob("*.py")):
        assert "mlflow" not in _top_level_imports(path), path.name


def test_serving_does_not_import_the_training_stack():
    for path in sorted(Path(serving_pkg.__file__).parent.glob("*.py")):
        imports = _all_imports(path)
        assert "sklearn" not in _top_level_imports(path) or path.name == "service.py", path.name
        assert "airbnb_ops" not in imports  # relative imports only
