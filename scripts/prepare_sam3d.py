"""Adapt isolated upstream checkout for mesh-only execution without Kaolin binaries."""

from pathlib import Path

root = (
    Path(__file__).resolve().parents[1]
    / ".models/code/sam-3d-objects-main/sam3d_objects"
)
path = root / "model/backbone/tdfy_dit/representations/mesh/flexicubes/flexicubes.py"
source = path.read_text()
old = "from kaolin.utils.testing import check_tensor"
if old in source:
    path.write_text(
        source.replace(
            old,
            """# SimGen: FlexiCubes only uses shape validation with throw=False.
def check_tensor(value, shape, throw=False):
    return value.ndim == len(shape) and all(b is None or a == b for a,b in zip(value.shape,shape))
""",
        )
    )
