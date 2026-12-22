"""A copy of brain3d.py with parameter lines changed, next to it (the scripts have no command-line options, and the
output path follows the script); prints its name. Values are Python source, or plain text for strings:

    python nots/case.py TAG=h15_on MESH=brain_h15.msh HEAT=False
"""
import ast
import re
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent.parent
text = (folder / "brain3d.py").read_text()
params = dict(a.split("=", 1) for a in sys.argv[1:])
for key, value in params.items():
    try:
        ast.literal_eval(value)
    except (ValueError, SyntaxError):
        value = repr(value)
    text, n = re.subn(rf"^{re.escape(key)} = .*$", f"{key} = {value}", text, count=1, flags=re.M)
    if n != 1:
        raise SystemExit(f"no parameter line '{key} = ...' in brain3d.py")
name = f"brain3d_case_{params['TAG']}.py"
(folder / name).write_text(text)
print(name)
