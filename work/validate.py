"""Structural checks for a Scratch 3 archive. Run with python validate.py file.sb3."""

import argparse
import hashlib
import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def parse_json(raw):
    def reject(value):
        raise ValueError(f"Invalid JSON number {value}")

    return json.loads(raw, object_pairs_hook=unique_keys, parse_constant=reject)


KINDS = {"VARIABLE": "variables", "LIST": "lists", "BROADCAST_OPTION": "broadcasts"}
PRIMITIVES = {11: "broadcasts", 12: "variables", 13: "lists"}


def symbols(target):
    result = {}
    for kind in KINDS.values():
        entries = target.get(kind, {})
        check(isinstance(entries, dict), f"Invalid {kind}")
        for key, record in entries.items():
            check(key and key not in result, f"Invalid or reused symbol id {key!r}")
            if kind == "broadcasts":
                name = record
            else:
                check(isinstance(record, list) and len(record) >= 2, f"Bad {kind} entry {record}")
                name = record[0]
                if kind == "lists":
                    check(isinstance(record[1], list), f"Bad list contents {key}")
            check(isinstance(name, str), f"Invalid symbol name {name!r}")
            result[key] = (kind, name)
    return result


def check_blocks(target, globals_):
    blocks = target["blocks"]
    check(isinstance(blocks, dict), "Invalid block dictionary")
    scope = globals_ | symbols(target)
    edges = defaultdict(list)
    owners = {}
    roots = []
    calls = []
    definitions = {}
    prototypes = set()
    bound = set()

    def symbol(kind, pair, at):
        check(isinstance(pair, list) and len(pair) >= 2, f"{at}: malformed {kind} reference")
        name, key = pair[:2]
        check(scope.get(key) == (kind, name), f"{at}: unresolved {kind} {name!r} ({key!r})")

    def primitive(value, at):
        check(isinstance(value, list) and len(value) >= 2 and value[0] in range(4, 14),
              f"{at}: malformed primitive {value!r}")
        if value[0] in PRIMITIVES:
            symbol(PRIMITIVES[value[0]], value[1:], at)

    def link(parent, child, slot):
        at = f"{parent}.{slot}"
        if isinstance(child, list):
            check(slot != "next", f"{at}: inline primitive as next block")
            primitive(child, at)
            return
        check(isinstance(child, str) and child in blocks, f"{at}: missing block {child!r}")
        check(child not in owners, f"{at}: {child} already linked from {owners.get(child)}")
        owners[child] = at
        edges[parent].append(child)
        b = blocks[child]
        check(isinstance(b, dict) and b.get("parent") == parent, f"{at}: bad parent of {child}")

    def mutation_array(mutation, field, at):
        value = mutation[field]
        if isinstance(value, str):
            value = parse_json(value)
        check(isinstance(value, list), f"{at}: {field} must be an array")
        return value

    for key, block in blocks.items():
        if isinstance(block, list):
            primitive(block, key)
            check(block[0] in (12, 13) and len(block) == 5, f"{key}: invalid free reporter")
            roots.append(key)
            continue
        op = block["opcode"]
        check(isinstance(op, str) and op, f"{key}: empty opcode")
        parent = block["parent"]
        check(block["topLevel"] is (parent is None), f"{key}: inconsistent topLevel")
        if parent is None:
            roots.append(key)
        if block["next"] is not None:
            link(key, block["next"], "next")
        inputs = block["inputs"]
        for name, data in inputs.items():
            check(isinstance(data, list) and data and data[0] in (1, 2, 3)
                  and len(data) == (3 if data[0] == 3 else 2),
                  f"{key}.{name}: malformed input {data!r}")
            for value in data[1:]:
                if value is not None:
                    link(key, value, name)
        for name, field in block["fields"].items():
            if name in KINDS:
                symbol(KINDS[name], field, f"{key}.{name}")
        if op == "procedures_definition":
            proto = inputs["custom_block"][1]
            check(block["topLevel"] and blocks[proto]["opcode"] == "procedures_prototype",
                  f"{key}: invalid custom block prototype")
            bound.add(proto)
        if op not in ("procedures_prototype", "procedures_call"):
            continue
        mutation = block["mutation"]
        code = mutation["proccode"]
        ids = mutation_array(mutation, "argumentids", key)
        check(len(ids) == len(set(ids)), f"{key}: repeated argument id")
        types = re.findall(r"(?<!\\)%([snb])", code)
        check(len(types) == len(ids), f"{key}: placeholder count mismatch for {code!r}")
        check(set(inputs) <= set(ids), f"{key}: unknown arguments for {code!r}")
        for arg, kind in zip(ids, types):
            check(kind == "b" or arg in inputs, f"{key}: missing argument {arg!r}")
        if op == "procedures_call":
            calls.append((key, code, ids))
            continue
        prototypes.add(key)
        check(code not in definitions, f"{key}: duplicate procedure {code!r}")
        definitions[code] = ids
        names = mutation_array(mutation, "argumentnames", key)
        defaults = mutation_array(mutation, "argumentdefaults", key)
        check(len(names) == len(defaults) == len(ids), f"{key}: argument metadata mismatch")
        for arg, kind, name in zip(ids, types, names):
            reporter = blocks[inputs[arg][1]]
            expected = "argument_reporter_" + ("boolean" if kind == "b" else "string_number")
            check(reporter["opcode"] == expected and reporter["fields"]["VALUE"][0] == name,
                  f"{key}: invalid argument reporter {name!r}")

    check(bound == prototypes, f"Unbound procedure prototypes {prototypes - bound}")
    for key, code, ids in calls:
        check(code in definitions, f"{key}: undefined procedure {code!r}")
        check(definitions[code] == ids, f"{key}: mismatched argument ids for {code!r}")
    seen = set()
    pending = roots.copy()
    while pending:
        key = pending.pop()
        check(key not in seen, f"Cycle or duplicate block {key}")
        seen.add(key)
        pending.extend(edges[key])
    check(len(seen) == len(blocks), f"Unreachable blocks {sorted(set(blocks) - seen)[:8]}")
    return Counter(blocks=len(blocks), scripts=len(roots), procedures=len(definitions), calls=len(calls))


def validate(path):
    counts = Counter()
    with zipfile.ZipFile(path) as archive:
        check(archive.testzip() is None, "ZIP CRC error")
        files = archive.namelist()
        check(len(files) == len(set(files)), "Repeated ZIP entry")
        project = parse_json(archive.read("project.json"))
        check(project["meta"]["semver"].startswith("3."), "Expected Scratch 3")
        targets = project["targets"]
        check(targets and targets[0]["isStage"] and sum(t["isStage"] for t in targets) == 1,
              "Missing or duplicate stage")
        globals_ = symbols(targets[0])
        assets = set()
        for target in targets:
            name = target["name"]
            try:
                counts.update(check_blocks(target, globals_))
                check(0 <= target["currentCostume"] < len(target["costumes"]), "Invalid current costume")
                for item in target["costumes"]:
                    for field in ("rotationCenterX", "rotationCenterY"):
                        check(math.isfinite(item[field]), f"Bad {field}")
                for item in target["costumes"] + target["sounds"]:
                    fmt = item["dataFormat"]
                    filename = f"{item['assetId']}.{fmt}"
                    check(filename == item.get("md5ext", filename), f"Bad md5ext {filename}")
                    if filename in assets:
                        continue
                    raw = archive.read(filename)
                    check(raw and hashlib.md5(raw).hexdigest() == item["assetId"], f"Bad MD5 {filename}")
                    if fmt == "svg":
                        root = ElementTree.fromstring(raw)
                        check(root.tag.rsplit("}", 1)[-1] == "svg", f"Invalid SVG {filename}")
                    if fmt == "png":
                        check(raw.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG {filename}")
                    assets.add(filename)
            except (LookupError, ValueError, TypeError, ElementTree.ParseError) as exc:
                raise ValueError(f"{name}: {exc}") from exc
        counts.update(targets=len(targets), assets=len(assets))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    try:
        result = validate(parser.parse_args().archive)
    except (OSError, zipfile.BadZipFile, LookupError, ValueError, TypeError) as error:
        sys.exit(f"FAIL: {error}")
    print("OK:", ", ".join(f"{k}={v}" for k, v in result.items()))
