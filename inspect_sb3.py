"""静态检查《像素绘梦》1.0 纯 Scratch 工程，仅适用于本项目。

请与 compile_sb3.py 放在同一目录。两个脚本都只用 Python 标准库。
不执行积木。指定 --weights 时按编译器的精度规则逐项核对 19 张表。
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

# 即使使用 python -I 也能加载工具包中配套的编译器。
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compile_sb3 as compiler


SIZES = compiler.SIZES
ATTRIBUTES = "发色 瞳色 背景色 肤色 衣着配色 背景纹理 后发 服装 脸型 嘴形 眼形 眉形 鬓发 刘海 头饰 前景点缀 构图".split()
LENGTHS = {
    **compiler.LENGTHS,
    "保留表": compiler.STEPS, "信号表": compiler.STEPS,
    "搭配权重": sum(SIZES[i] * SIZES[j] for i, j in compiler.PAIRS),
    **{name: len(compiler.PAIRS) for name in ("搭配依据", "搭配目标", "评分起点", "搭配起点")},
}
require = compiler.require


def read_procedure(sprite, target_index, name):
    """沿真实的 next 和 inputs 反读两段脚本，仅处理它们用到的指令。"""
    blocks = sprite["blocks"]
    matching = [(key, b) for key, b in blocks.items() if b.get("mutation", {}).get("proccode") == name]
    prototypes = [(key, b) for key, b in matching if b["opcode"] == "procedures_prototype"]
    require(len(prototypes) == 1, f"找不到唯一的自定义积木“{name}”")
    proto_id, proto = prototypes[0]
    define_id = proto["parent"]
    definition = blocks[define_id]
    require(definition["opcode"] == "procedures_definition" and
            definition["inputs"]["custom_block"][1] == proto_id, f"“{name}”定义链接损坏")
    first = definition["next"]
    require(first in blocks, f"“{name}”的定义体为空")
    seen, code = set(), []

    def visit(key):
        require(key not in seen, f"“{name}”中积木 {key} 循环或重复引用")
        seen.add(key)
        return blocks[key]

    def expr(token):
        if isinstance(token, list):  # Scratch 内联常数或变量 [类型, 显示值, 可选 ID]
            return str(token[1])
        block = visit(token)
        op, inputs = block["opcode"], block["inputs"]
        if op == "data_itemoflist":
            return f'{block["fields"]["LIST"][0]}[{expr(inputs["INDEX"][1])}]'
        symbols = {"operator_add": "+", "operator_subtract": "-", "operator_multiply": "*", "operator_lt": "<"}
        require(op in symbols, f"无法解读表达式 {token} 的 {op}")
        prefix = "OPERAND" if op == "operator_lt" else "NUM"
        left, right = (expr(inputs[prefix + k][1]) for k in ("1", "2"))
        return f"({left} {symbols[op]} {right})"

    def statements(key, level=0):
        while key is not None:
            b = visit(key)
            op, inputs = b["opcode"], b["inputs"]
            field = next(iter(b["fields"].values()), [""])[0]
            if op == "procedures_call":
                text = "调用 " + b["mutation"]["proccode"]
            elif op == "control_repeat":
                text = f'重复 {expr(inputs["TIMES"][1])} 次'
            elif op == "control_if":
                text = f'如果 {expr(inputs["CONDITION"][1])}'
            elif op == "data_deletealloflist":
                text = "清空 " + field
            elif op in ("data_setvariableto", "data_changevariableby"):
                sign = "=" if op == "data_setvariableto" else "+="
                text = f'{field} {sign} {expr(inputs["VALUE"][1])}'
            elif op == "data_addtolist":
                text = f'{field}.追加({expr(inputs["ITEM"][1])})'
            elif op == "data_replaceitemoflist":
                text = f'{field}[{expr(inputs["INDEX"][1])}] = {expr(inputs["ITEM"][1])}'
            else:
                raise ValueError(f"无法解读语句 {key} 的 {op}")
            code.append(f"{key}  " + "  " * level + text)
            if "SUBSTACK" in inputs:
                statements(inputs["SUBSTACK"][1], level + 1)
            key = b["next"]

    statements(first)
    return {
        "source": f"project.json#/targets/{target_index}/blocks/{define_id}",
        "definition": define_id, "prototype": proto_id, "entry": first,
        "calls": [key for key, b in matching if b["opcode"] == "procedures_call"],
        "script_xy": [definition["x"], definition["y"]],
        "pseudocode": code,
    }


def inspect_tables(sprite, weights):
    lists, readers = {}, {name: [] for name in LENGTHS}
    for key, (name, values) in sprite["lists"].items():
        require(name not in lists, f"重复列表 {name}")
        lists[name] = (key, values)
    require(lists["组宽"][1] == SIZES, "模板的 17 组属性宽度不匹配")
    for name, width in (("嘴形映射", 16), ("眼形映射", 32), ("眉形映射", 28 * 8)):
        compiler.array(lists[name][1], 26 * width, name)
    for key, block in sprite["blocks"].items():
        if block["opcode"] == "data_itemoflist":
            name, list_id = block["fields"]["LIST"]
            if name in readers:
                require(name in lists and lists[name][0] == list_id, f"{key} 引用了错误的 {name} 列表 ID")
                readers[name].append(key)
    expected = compiler.compile_tables(weights) if weights is not None else None
    report = {}
    for name, length in LENGTHS.items():
        list_id, values = lists[name]
        compiler.numbers(values, length, name)
        require(readers[name], f"未找到读取 {name} 的积木")
        row = {"id": list_id, "length": length, "read_blocks": readers[name]}
        if expected is not None:
            target = compiler.numbers(expected[name], length, name)
            row["differences"] = sum(a != b for a, b in zip(values, target))
            if row["differences"]:
                i = next(i for i in range(length) if values[i] != target[i])
                row["first_difference"] = {"scratch_index": i + 1, "actual": values[i], "expected": target[i]}
        report[name] = row
    return report


def inspect(sb3, weights=None):
    with zipfile.ZipFile(sb3) as archive:
        names = archive.namelist()
        require(len(set(names)) == len(names) and "project.json" in names, "缺少 project.json 或文件重名")
        require(archive.getinfo("project.json").file_size < compiler.MAX_JSON, "project.json 过大")
        raw = archive.read("project.json")
    project = compiler.document(raw, "project.json")
    require(project["meta"]["semver"] == "3.0.0" and project["extensions"] == ["pen"],
            "请使用《像素绘梦》1.0 纯 Scratch 3 工程，仅含画笔扩展")
    targets = project["targets"]
    matches = [(i, t) for i, t in enumerate(targets) if not t["isStage"] and t["name"] == compiler.SPRITE]
    require(len(matches) == 1, f"需要唯一的“{compiler.SPRITE}”角色")
    index, sprite = matches[0]
    tables = inspect_tables(sprite, weights)
    blocks = [b for t in targets for b in t["blocks"].values()]
    assets = {item["md5ext"] for t in targets for item in t["costumes"] + t["sounds"]}
    require(assets.issubset(names), "模板缺少被引用的造型或声音文件")
    return {
        "project": {
            "json_bytes": len(raw), "json_sha256": hashlib.sha256(raw).hexdigest(),
            "targets": len(targets), "sprites": sum(not t["isStage"] for t in targets),
            "assets": len(assets), "extensions": project["extensions"],
            "blocks": len(blocks), "scripts": sum(b["topLevel"] for b in blocks),
            "procedures": sum(b["opcode"] == "procedures_definition" for b in blocks),
            "calls": sum(b["opcode"] == "procedures_call" for b in blocks),
        },
        "sprite": compiler.SPRITE, "list_source": f"project.json#/targets/{index}/lists",
        "attributes": dict(zip(ATTRIBUTES, SIZES)),
        "procedures": {n: read_procedure(sprite, index, n) for n in ("去噪层甲", "推进扩散")},
        "tables": tables, "values": sum(LENGTHS.values()),
        "weights_match": None if weights is None else all(not row["differences"] for row in tables.values()),
    }


def summarize(report):
    p = report["project"]
    print(f'《像素绘梦》1.0    {p["sprites"]} 个角色和舞台，{p["assets"]} 项资源，'
          f'{p["blocks"]} 个积木，{p["scripts"]} 段脚本，{p["procedures"]} 个自定义积木')
    for name, proc in report["procedures"].items():
        print(f'{name}    定义 {proc["definition"]}    入口 {proc["entry"]}    {proc["source"]}')
    print(f'属性宽度    {len(SIZES)} 组，共 {sum(SIZES)} 项')
    print("模型表长    " + "  ".join(f'{n}={v["length"]}' for n, v in report["tables"].items()))
    for name, row in report["tables"].items():
        if row.get("differences"):
            d = row["first_difference"]
            print(f'{name} 有 {row["differences"]} 项不同，首处为 Scratch 第 {d["scratch_index"]} 项，'
                  f'工程值 {d["actual"]}，编译值 {d["expected"]}')
    if report["weights_match"] is None:
        print("结构、属性、表长及读取引用检查通过。未指定 --weights，未比较模型数值。")
    elif report["weights_match"]:
        print(f'{len(LENGTHS)} 张表的 {report["values"]:,} 个数值均与编译结果一致。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sb3", required=True, type=Path, help="本项目的 1.0 纯 Scratch 工程")
    parser.add_argument("--weights", type=Path, help="含 run.json 和 pairing.json 的目录")
    parser.add_argument("--out", type=Path, help="新建包含积木伪代码和检查结果的 JSON 报告")
    args = parser.parse_args()
    try:
        if args.out:
            require(args.out.suffix.lower() == ".json", "--out 应指向 .json 文件")
            require(not args.out.exists() and not args.out.is_symlink(), f"拒绝覆盖已有路径 {args.out}")
        report = inspect(args.sb3, args.weights)
        summarize(report)
        if args.out:
            data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as f:
                f.write(data + "\n")
            print(f"已写入 {args.out}")
    except KeyError as exc:
        parser.error(f"缺少字段或列表 {exc}")
    except (OSError, ValueError, TypeError, IndexError, AttributeError, RuntimeError,
            OverflowError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    return 1 if report["weights_match"] is False else 0


if __name__ == "__main__":
    sys.exit(main())
