"""核验《像素绘梦》发布版训练集。脚本流式读取图像，训练文件保持只读。"""
import argparse
import hashlib
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np


DEFAULT = Path(__file__).resolve().parent / "work/training_v2_5/trainset.npz"
SHA256 = "1b7179c4551ccba7c4f2189b18951813688fa72c33e554e1cfb257db67d4896d"
N = 196608
SIZES = (20, 10, 16, 5, 10, 16, 18, 11, 9, 16, 32, 8, 12, 28, 20, 22, 26)
FIRST = (15, 0, 0, 1, 5, 6, 15, 10, 5, 6, 4, 1, 5, 8, 18, 0, 14)
FIELDS = (
    "hair_color", "eye_color", "background", "skin", "outfit_color", "pattern",
    "back_hair", "outfit", "jaw", "mouth", "eyes", "brows", "side_locks",
    "fringe", "headwear", "accessory", "pose",
)
COUNT = 24


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def rows(archive, key, shape, dtype, batch=256):
    """每批读取完整的若干行。发布包由 np.savez 写成 C 顺序的 NPY 1.0。"""
    with archive.open(key + ".npy") as stream:
        fmt = np.lib.format
        require(fmt.read_magic(stream) == (1, 0), f"{key} 的 NPY 版本不符")
        actual, fortran, kind = fmt.read_array_header_1_0(stream)
        require(actual == shape and not fortran, f"{key} 的形状或存储顺序有误，实际为 {actual}")
        require(kind == np.dtype(dtype), f"{key} 应为 {dtype}，实际为 {kind}")
        print(f"{key}  {kind}  {actual}")
        stride = int(np.prod(shape[1:])) * kind.itemsize
        for start in range(0, shape[0], batch):
            count = min(batch, shape[0] - start)
            block = stream.read(count * stride)
            require(len(block) == count * stride, f"{key} 在第 {start} 行后数据不全")
            yield start, np.frombuffer(block, dtype=kind).reshape((count, *shape[1:]))
        require(not stream.read(1), f"{key} 的末尾包含多余数据")


def check(path):
    """读取整个数据集，检查字节摘要、数组、标签和取值范围，保留前 24 张原始图。"""
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        print(f"SHA-256  {digest}")
        require(digest == SHA256, f"文件与发布版不一致。预期 SHA-256 为 {SHA256}")
        source.seek(0)
        with ZipFile(source) as archive:
            keys = sorted(archive.namelist())
            require(keys == ["sizes.npy", "x.npy", "y.npy"], f"训练集键名有误，实际为 {keys}")
            for _, sizes in rows(archive, "sizes", (len(FIELDS),), "<i8"):
                require(tuple(sizes) == SIZES, f"各组标签数有误，实际为 {sizes.tolist()}")
            seen = np.zeros((len(FIELDS), max(SIZES)), dtype=bool)
            for start, codes in rows(archive, "y", (N, len(FIELDS)), "<i8", 4096):
                invalid = (codes < 0) | (codes >= sizes)
                if invalid.any():
                    i, j = np.argwhere(invalid)[0]
                    raise ValueError(f"y[{start+i}, {j}] 超出范围，实际值为 {codes[i,j]}")
                if start == 0:
                    first = codes[0].tolist()
                    require(tuple(first) == FIRST, f"首条标签有误，实际为 {first}")
                seen[np.arange(len(FIELDS)), codes] = True
            require(np.array_equal(seen.sum(1), sizes), "存在训练集中未出现的标签值")
            for start, images in rows(archive, "x", (N, 64, 64, 3), "uint8"):
                # uint8 固定在 0–255，遍历至末尾也会触发 ZIP 成员的 CRC 检验。
                if start == 0:
                    samples = images[:COUNT].copy()
    print(f"sizes  {sizes.tolist()}")
    print(f"y[0]  {first}")
    print("  ".join(f"{name}={code}" for name, code in zip(FIELDS, first)))
    print(f"x[0] RGB SHA-256  {hashlib.sha256(samples[0]).hexdigest()}")
    print(f"已核验 {N:,} 张图像及对应标签，{len(FIELDS)} 组共 {int(seen.sum())} 个取值。")
    return samples


def write_preview(samples, path):
    """数据按数组顺序排列。每个原始像素显示为 3×3 色块。"""
    from PIL import Image, ImageDraw, ImageFont

    sheet = Image.new("RGB", (1264, 992), "#F6F7FC")
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=23)
    label = ImageFont.load_default(size=17)
    draw.text((20, 20), "Pixel Dreams  /  CC0", fill="#18213B", font=title)
    draw.text((1240, 34), "196,608 samples    /    64 x 64 RGB    /    3x",
              fill="#545D77", font=label, anchor="rm")
    for index, pixels in enumerate(samples):
        x, y = 16 + (index % 6) * 208, 64 + (index // 6) * 230
        image = Image.fromarray(pixels).resize((192, 192), Image.Resampling.NEAREST)
        sheet.paste(image, (x + 4, y))
        draw.text((x + 100, y + 209), f"x[{index}]", fill="#26314D",
                  font=label, anchor="mm")
    save(sheet, path)


def save(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    print(f"已保存 {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT, help="指定 trainset.npz 路径")
    parser.add_argument("--preview", type=Path, help="将前 24 张样本按序排成一张 PNG")
    parser.add_argument("--first", type=Path, help="将第 0 条样本保存为原尺寸 PNG")
    args = parser.parse_args()
    destinations = [p.resolve() for p in (args.first, args.preview) if p is not None]
    if len(set(destinations)) != len(destinations) or args.data.resolve() in destinations:
        parser.error("训练文件、首图与预览图的路径不能相同")
    if any(p.suffix.lower() != ".png" for p in destinations):
        parser.error("样本图需使用 .png 扩展名")
    try:
        samples = check(args.data)
        if args.first:
            from PIL import Image
            save(Image.fromarray(samples[0]), args.first)
        if args.preview:
            write_preview(samples, args.preview)
    except (OSError, BadZipFile, ValueError, EOFError) as exc:
        parser.exit(1, f"核验或导出失败。{exc}\n")


if __name__ == "__main__":
    main()
