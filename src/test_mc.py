import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from jax._src.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir

from pphlo_to_hal.compiler import parser_command


ROOT = Path(__file__).resolve().parents[1]


class DriverTest(unittest.TestCase):
    def run_mc(self, cwd, *args, check=True):
        return subprocess.run(
            [ROOT / "src/mc", *args], cwd=cwd,
            check=check, capture_output=True, text=True,
        )

    @unittest.skipUnless(shutil.which(parser_command("-")[0]), "requires gpu-mpc-opt")
    def test_hal_matches_two_stages(self):
        # The JAX frontend exercises the same driver on systems without torch-xla.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "model.py").write_text(
                'import numpy as np\n'
                'FRAMEWORK = "jax"\n'
                'def program(device):\n'
                '    x = device("P1")(lambda: np.arange(3, dtype=np.int32))()\n'
                '    return device("SPU")(lambda a: a + a)(x)\n'
            )
            self.run_mc(work, "--emit", "hal", "model.py")
            direct = (work / "model.hal.mlir").read_text()
            self.assertIn('"hal.add_aa"', direct)
            self.assertFalse((work / "model.pphlo.mlir").exists())
            self.run_mc(work, "--emit", "pphlo", "model.py")
            self.assertIn("pphlo.add", (work / "model.pphlo.mlir").read_text())
            self.run_mc(work, "--emit", "hal", "model.pphlo.mlir", "-o", "staged.mlir")
            with make_ir_context() as ctx:
                ctx.allow_unregistered_dialects = True
                # File and pipe input have different MLIR source locations.
                self.assertEqual(str(ir.Module.parse(direct)),
                                 str(ir.Module.parse((work / "staged.mlir").read_text())))

    def test_rejects_overwriting_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "task.py"
            source.write_text("# source\n")
            result = self.run_mc(tmp, "task.py", "-o", "task.py", check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("input and output", result.stderr)
            self.assertEqual(source.read_text(), "# source\n")
