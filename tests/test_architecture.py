"""Verify the import boundaries and ownership of shared contracts."""

import ast
import unittest
from pathlib import Path


def import_targets(node: ast.Import | ast.ImportFrom) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if node.module is None:
        return []
    return [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]


class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app = Path(__file__).resolve().parents[1] / "app"
        cls.sources = {
            path.relative_to(app).as_posix(): ast.parse(path.read_bytes(), filename=str(path))
            for path in sorted(app.rglob("*.py"))
        }

    def test_application_import_boundaries(self):
        for path, tree in self.sources.items():
            typing_only = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.If) and ast.unparse(node.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):
                    for statement in node.body:
                        typing_only.update(ast.walk(statement))

            for node in ast.walk(tree):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                location = f"{path}:{node.lineno}"
                if isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0, location)
                for target in import_targets(node):
                    if path.startswith("common/"):
                        self.assertFalse((target + ".").startswith("app.modules."), location)
                    if path.startswith("modules/optimizer/") and node not in typing_only:
                        self.assertFalse((target + ".").startswith("app.modules.diagnostics."), location)
                    if path.startswith("modules/orchestrator/"):
                        self.assertFalse(target.endswith("._index_evaluation_dataset"), location)
                    if path in ("common/__init__.py", "modules/__init__.py") and node not in typing_only:
                        package = path.split("/")[0]
                        self.assertFalse(target.startswith(f"app.{package}."), location)

    def test_common_contracts_have_single_definitions(self):
        owners = {
            "DiagnosisStatus": "common/enums.py",
            "SuggestedScope": "common/enums.py",
            "METRIC_NAMES": "common/metrics.py",
            "EXECUTION_METRIC_NAMES": "common/metrics.py",
        }
        definitions = {name: [] for name in owners}
        for path, tree in self.sources.items():
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name in definitions:
                    definitions[node.name].append(path)
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in definitions:
                            definitions[target.id].append(path)
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    if node.target.id in definitions:
                        definitions[node.target.id].append(path)

        self.assertEqual(definitions, {name: [path] for name, path in owners.items()})


if __name__ == "__main__":
    unittest.main()
