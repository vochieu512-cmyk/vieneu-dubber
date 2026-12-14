import ast
from pathlib import Path


def test_tts_base_model_disables_default_gguf_for_lora():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    loader = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_load_tts_runtime"
    )
    vieneu_call = next(
        node for node in ast.walk(loader)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Vieneu"
    )
    arguments = {keyword.arg: keyword.value for keyword in vieneu_call.keywords}

    assert isinstance(arguments.get("gguf_filename"), ast.Constant)
    assert arguments["gguf_filename"].value is None
