import ast
import unittest
from pathlib import Path


class EntrypointTests(unittest.TestCase):
    def test_main_block_launches_the_app(self):
        source = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        main_blocks = [
            node for node in tree.body
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
        ]
        self.assertTrue(main_blocks, "app.py thiếu khối if __name__ == '__main__'")
        launched = any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "launch"
            for block in main_blocks
            for call in ast.walk(block)
        )
        self.assertTrue(launched, "Khối __main__ phải gọi app.launch()")


if __name__ == "__main__":
    unittest.main()
