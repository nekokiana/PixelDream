"""使用新权重从源码重新生成全部积木和资源，原文件保持不变。"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from compile_sb3 import compile_tables

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "work" / "avatar7"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.suffix.lower() != ".sb3" or args.out.exists() or args.out.is_symlink():
        p.error("--out 应为新的 .sb3 路径")
    compile_tables(args.weights)
    with tempfile.TemporaryDirectory(prefix="pixeldream-") as tmp:
        work = Path(tmp) / "work"
        art = work / "avatar7"
        outputs = Path(tmp) / "outputs"
        art.mkdir(parents=True)
        outputs.mkdir()
        shutil.copyfile(ROOT / "work/blocks.py", work / "blocks.py")
        for path in SOURCE.glob("*.py"):
            shutil.copyfile(path, art / path.name)
        for name in ("run.json", "pairing.json"):
            shutil.copyfile(args.weights / name, art / name)
        cover = "像素绘梦2·封面.png"
        shutil.copyfile(ROOT / "outputs" / cover, outputs / cover)
        subprocess.run([sys.executable, str(art / "build.py")], check=True)
        built = outputs / "像素绘梦1.0·从噪声到头像.sb3"
        subprocess.run([sys.executable, str(ROOT / "work/validate.py"), str(built)], check=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as target, built.open("rb") as src:
            shutil.copyfileobj(src, target)
    print("SB3", args.out)


if __name__ == "__main__":
    main()
