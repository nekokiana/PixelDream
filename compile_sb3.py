"""为《像素绘梦》1.0 纯 Scratch 3 模板编译推理参数，仅需 Python 标准库。

复用模板已编译的积木、美术、界面和资源。仅替换采样角色的 19 张列表，
不训练模型，不改变网络结构。导入的是 run.json 和配套的 pairing.json，
无需加载 PyTorch 检查点。
"""

import argparse
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile


SPRITE = "扩散采样与像素画笔"
D, H, STEPS = 96, 224, 12
SIZES = [20, 10, 16, 5, 10, 16, 18, 11, 9, 16, 32, 8, 12, 28, 20, 22, 26]
PAIRS = {(10, 9), (10, 11), (13, 6), (13, 12), (13, 14), (15, 16)}
LENGTHS = {
    "W1": H * D, "B1": STEPS * H,
    "W2": H * H, "B2": STEPS * H,
    "W3": D * H, "B3": STEPS * D,
    "WC": sum(SIZES) * D, "BC": sum(SIZES),
    "A": STEPS, "B": STEPS, "P": STEPS, "Q": STEPS,
}
MAX_JSON = 5_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def object_without_duplicates(items):
    obj = {}
    for key, value in items:
        require(key not in obj, f"JSON 中存在重复字段 {key!r}")
        obj[key] = value
    return obj


def document(raw, name):
    try:
        data = json.loads(raw, object_pairs_hook=object_without_duplicates)
    except ValueError as exc:
        raise ValueError(f"{name} 解析失败，{exc}") from exc
    require(isinstance(data, dict), f"{name} 顶层必须为 JSON 对象")
    return data


def array(values, length, name):
    require(isinstance(values, list) and len(values) == length,
            f"{name} 必须是长度为 {length} 的数组")
    return values


def numbers(values, length, name):
    for index, value in enumerate(array(values, length, name)):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{name}[{index}] 必须是有限数值")
    return values


def schedule(net, tables):
    """校验速度参数化的 DDIM 系数，并生成像素更新的两张表。"""
    alpha = numbers(net["alpha"], STEPS + 1, "alpha")
    sigma = numbers(net["sigma"], STEPS + 1, "sigma")
    require((alpha[0], sigma[0], alpha[-1], sigma[-1]) == (0, 1, 1, 0),
            "时间表必须以纯噪声 (0, 1) 开始，以 (1, 0) 结束")
    keep, signal = [], []
    for i in range(STEPS):
        a, s, an, sn = alpha[i], sigma[i], alpha[i + 1], sigma[i + 1]
        require(a < an and s > sn and abs(a*a + s*s - 1) < 1e-6,
                f"第 {i+1} 步的 α、σ 应位于单位圆上，α 递增，σ 递减")
        # z' = α' (αz − σv) + σ' (σz + αv) = Az + Bv
        expected = {"A": a*an + s*sn, "B": a*sn - s*an, "P": a, "Q": -s}
        for key, value in expected.items():
            require(abs(net[key][i] - value) < 1e-6,
                    f"{key}[{i}] 与 alpha、sigma 的 DDIM 时间表不符")
        keep.append(sn / s)
        signal.append(an - keep[-1] * a)
    require(tables["A"][0] != 0, "轨迹检查需要非零的首步 A")
    require(tables["A"][-1] == tables["P"][-1] and tables["B"][-1] == tables["Q"][-1],
            "末步潜变量必须等于无噪估计")
    tables.update(保留表=keep, 信号表=signal)


def pairing_tables(heads):
    """每个条件表按行展开。组编号和两类起点都转为 Scratch 的一基索引。"""
    result = dict(搭配权重=[], 搭配依据=[], 搭配目标=[], 评分起点=[], 搭配起点=[])
    unused = PAIRS.copy()
    for i, head in enumerate(array(heads, len(PAIRS), "heads")):
        src, dst, matrix = array(head, 3, f"heads[{i}]")
        require(type(src) is int and type(dst) is int and (src, dst) in unused,
                f"heads[{i}] 包含重复或不支持的搭配组")
        unused.remove((src, dst))
        result["搭配依据"].append(src + 1)
        result["搭配目标"].append(dst + 1)
        result["评分起点"].append(sum(SIZES[:dst]) + 1)
        result["搭配起点"].append(len(result["搭配权重"]) + 1)
        for j, row in enumerate(array(matrix, SIZES[src], f"heads[{i}][2]")):
            result["搭配权重"].extend(numbers(row, SIZES[dst], f"heads[{i}][2][{j}]"))
    return result


def compile_tables(weights):
    raw = (weights / "run.json").read_bytes()
    net = document(raw, "run.json")
    pairing = document((weights / "pairing.json").read_bytes(), "pairing.json")
    require(pairing["model"] == hashlib.sha256(raw).hexdigest(),
            "pairing.json 与 run.json 的 SHA-256 不符，请使用同次训练的配套文件。"
            "重新排版 run.json 也会改变摘要。")
    for key, expected in (("D", D), ("H", H)):
        require(type(net[key]) is int and net[key] == expected, f"{key} 必须为 {expected}")
    require(net["sizes"] == SIZES and all(type(x) is int for x in net["sizes"]),
            f"17 组图像属性的宽度必须依次为 {SIZES}")
    # 对齐发布版 build.py 的八位有效数字。搭配表和像素时间表保持原精度。
    tables = {
        name: [float(f"{x:.8g}") for x in numbers(net[name], length, name)]
        for name, length in LENGTHS.items()
    }
    schedule(net, tables)
    tables.update(pairing_tables(pairing["heads"]))
    return tables


def patch_project(raw, tables):
    project = document(raw, "project.json")
    require(project["meta"]["semver"] == "3.0.0" and project["extensions"] == ["pen"],
            "请使用《像素绘梦》1.0 纯 Scratch 3 原版模板，仅含画笔扩展")
    matches = [t for t in project["targets"] if not t["isStage"] and t["name"] == SPRITE]
    require(len(matches) == 1, f"模板需要且只能有一个“{SPRITE}”角色")
    lists = {}
    for entry in matches[0]["lists"].values():
        name, values = array(entry, 2, "Scratch 列表定义")
        require(name not in lists and isinstance(values, list), f"模板列表 {name} 重名或无效")
        lists[name] = values
    require(lists.get("组宽") == SIZES, "模板造型字典与此网络不兼容")
    # 旧版本也有同名权重，1.0 特有的三张映射表可用于识别画法。
    for name, size in (("嘴形映射", 26*16), ("眼形映射", 26*32), ("眉形映射", 26*28*8)):
        array(lists.get(name), size, f"1.0 模板的{name}")
    for name, values in tables.items():
        target = array(lists.get(name), len(values), f"模板中的 {name}")
        target[:] = values  # 只改列表内容，保留积木引用的原列表 ID。
    encoded = json.dumps(project, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    require(len(encoded) < MAX_JSON, "编译后 project.json 达到 5 MB，请按训练脚本的精度导出")
    return encoded


def compile_sb3(template, weights, out):
    require(out.suffix.lower() == ".sb3", "输出名称应以 .sb3 结尾")
    require(not out.exists() and not out.is_symlink(), f"拒绝覆盖已有路径，请更换 --out {out}")
    tables = compile_tables(weights)
    buffer = io.BytesIO()
    with zipfile.ZipFile(template) as source:
        names = source.namelist()
        require(len(set(names)) == len(names) and "project.json" in names,
                "模板必须含根目录 project.json，且 ZIP 内不能有重名文件")
        require(source.getinfo("project.json").file_size < MAX_JSON, "模板 project.json 过大")
        project = patch_project(source.read("project.json"), tables)
        # 不将模板解压到磁盘。写入前读取全部资源，zipfile 同时检查各文件的 CRC。
        with zipfile.ZipFile(buffer, "w") as dest:
            dest.comment = source.comment
            for info in source.infolist():
                data = project if info.filename == "project.json" else source.read(info)
                dest.writestr(copy.copy(info), data, compresslevel=9)
    # 独占创建，即使编译期间有同名文件出现也不会覆盖它。
    with out.open("xb") as file:
        file.write(buffer.getbuffer())
    print(f"已写入 {out}，更新 {len(tables)} 张参数表，project.json 共 {len(project):,} 字节。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True, help="1.0 纯 Scratch 原版 SB3")
    parser.add_argument("--weights", type=Path, required=True, help="含 run.json 与 pairing.json 的目录")
    parser.add_argument("--out", type=Path, required=True, help="已有目录中的新 .sb3 文件名")
    args = parser.parse_args()
    try:
        compile_sb3(args.template, args.weights, args.out)
    except KeyError as exc:
        parser.error(f"模型或模板缺少字段 {exc}")
    except (OSError, ValueError, TypeError, OverflowError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
