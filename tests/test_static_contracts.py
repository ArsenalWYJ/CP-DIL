import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def top_level_functions(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    return {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}


class StaticContractTests(unittest.TestCase):
    def test_all_python_files_parse(self):
        files = sorted(ROOT.rglob("*.py"))
        self.assertGreater(len(files), 0)
        for path in files:
            with self.subTest(path=path.relative_to(ROOT)):
                ast.parse(
                    path.read_text(encoding="utf-8-sig"),
                    filename=str(path),
                    feature_version=(3, 8),
                )

    def test_all_python_files_compile_without_writing_bytecode(self):
        for path in sorted(ROOT.rglob("*.py")):
            with self.subTest(path=path.relative_to(ROOT)):
                compile(
                    path.read_text(encoding="utf-8-sig"),
                    str(path),
                    "exec",
                    dont_inherit=True,
                )

    def test_cdar_helpers_are_not_accidentally_nested(self):
        functions = top_level_functions(ROOT / "model" / "continual_image_replay_utils.py")
        required = {
            "allocate_Bi_from_alpha",
            "allocate_quota_with_caps",
            "allocate_Bid_from_level_domain",
            "select_mixed_topk_by_level_domain",
        }
        self.assertTrue(required.issubset(functions), required - functions)

    def test_local_import_targets_exist(self):
        prefixes = ("model", "baselines")
        for path in sorted(ROOT.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            modules = []
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    modules.append(node.module)
                elif isinstance(node, ast.Import):
                    modules.extend(alias.name for alias in node.names)
            for module in modules:
                if not module.startswith(prefixes):
                    continue
                candidate = ROOT.joinpath(*module.split("."))
                exists = candidate.with_suffix(".py").is_file() or (
                    candidate.is_dir() and (candidate / "__init__.py").is_file()
                )
                with self.subTest(path=path.relative_to(ROOT), module=module):
                    self.assertTrue(exists, candidate)

    def test_public_tdvcd_functions_exist(self):
        functions = top_level_functions(ROOT / "train_cp_dvcd.py")
        required = {
            "tdvcd_loss",
            "multilayer_tdvcd_loss",
            "build_tdvcd_layer_weights",
        }
        self.assertTrue(required.issubset(functions), required - functions)

    def test_public_cli_contract_is_spelled_out(self):
        text = (ROOT / "model" / "parse_args_cp_dvcd.py").read_text(
            encoding="utf-8-sig"
        )
        for option in (
            "--domain-order",
            "--stage",
            "--seed",
            "--kd-weight",
            "--tdvcd-weight",
            "--tdvcd-layers",
            "--enable-strs",
            "--disable-strs",
            "--memory-size",
        ):
            with self.subTest(option=option):
                self.assertIn(option, text)


if __name__ == "__main__":
    unittest.main()
