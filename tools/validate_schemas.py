#!/usr/bin/env python3
"""Validate JSON instances against the Dabi engine schemas in schemas/.

Stdlib-only (python3, no pip installs, no third-party imports). A probe on
2026-12-12 found the `jsonschema` package importable on the dev host
(version 4.26.0), but this script deliberately does NOT depend on it: it
implements the small JSON Schema subset the bundled schemas actually use,
so validation works on any machine with a stock python3. (The bundled
schemas were additionally cross-checked against the real `jsonschema`
library during their creation; see docs/research/schemas-note.md.)

Supported subset (anything else in a schema is treated as an annotation
and ignored, e.g. title/description/$id/$schema):

  $ref        local JSON pointers only ("#", "#/$defs/Name", "#/a/b");
              sibling keywords next to $ref are also evaluated.
  type        string, or list of strings ("object", "array", "string",
              "boolean", "null", "integer", "number"). JSON booleans are
              never numbers; a float with zero fraction counts as integer
              (matching JSON Schema); non-finite floats (Infinity/NaN,
              obtainable via Python's permissive json parser) are rejected
              for number/integer, mirroring the Rust readers' finiteness
              checks.
  const, enum (with JSON-accurate equality: true != 1, 1 == 1.0)
  required, properties, additionalProperties (true / false / schema)
  items       single schema applied to every element
  minItems, maxItems, minLength, maxLength
  minimum, maximum, exclusiveMinimum, exclusiveMaximum (numeric form)
  anyOf, oneOf, allOf, not

Usage:
  validate_schemas.py <instance.json> <schema.json> [<instance.json> <schema.json> ...]
      Validate each instance against its schema (pairs). Prints
      "PASS <instance>" or "FAIL <instance>: <path>: <message>" (first
      error only per file). Exit 0 if every pair passes, 1 if any fails,
      2 on usage / unreadable-file / unparseable-JSON errors.
  validate_schemas.py --self-test
      Build minimal valid/invalid instances in memory (dicts), assert
      accept/reject against the bundled schemas in ../schemas/, print a
      line per case and a summary. Exit 0 only if every case matches.
"""

import json
import math
import sys
from pathlib import Path


class FirstError(Exception):
    """Carries the first validation error found (path + message)."""

    def __init__(self, path, message):
        super().__init__(f"{path}: {message}")
        self.path = path
        self.message = message


def json_type_name(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "integer" if value.is_integer() else "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def is_integer_value(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value) and value.is_integer()


def is_number_value(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def type_matches(value, type_name):
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "null":
        return value is None
    if type_name == "integer":
        return is_integer_value(value)
    if type_name == "number":
        return is_number_value(value)
    raise ValueError(f"unsupported JSON Schema type: {type_name!r}")


def json_equal(a, b):
    """JSON-accurate equality for const/enum (true != 1; 1 == 1.0)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        # int/float handled above; remaining scalar/container type
        # mismatches (e.g. None vs 0, str vs list) are unequal.
        if isinstance(a, (int, float)) or isinstance(b, (int, float)):
            return False
        if a is None or b is None:
            return False
        if type(a) is not type(b):
            return False
    if isinstance(a, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    return a == b


def resolve_ref(ref, root_schema):
    if ref == "#":
        return root_schema
    if not ref.startswith("#/"):
        raise ValueError(f"unsupported $ref (local pointers only): {ref!r}")
    node = root_schema
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            raise ValueError(f"unresolvable $ref: {ref!r}")
        node = node[part]
    return node


def matches(instance, schema, root_schema):
    """True iff `instance` validates against `schema` (error swallowed)."""
    try:
        validate(instance, schema, root_schema, "$")
        return True
    except FirstError:
        return False


def validate(instance, schema, root_schema, path):
    """Raise FirstError on the first violation; return None if valid."""
    if schema is True:
        return
    if schema is False:
        raise FirstError(path, "value is not allowed (false schema)")
    if not isinstance(schema, dict):
        raise ValueError(f"invalid schema at {path}: {schema!r}")

    # $ref: validate against the target AND keep evaluating siblings
    # (draft 2020-12 semantics; our schemas put only descriptions beside).
    if "$ref" in schema:
        target = resolve_ref(schema["$ref"], root_schema)
        validate(instance, target, root_schema, path)
        siblings = {k: v for k, v in schema.items() if k != "$ref"}
        if siblings:
            validate(instance, siblings, root_schema, path)
        return

    if "const" in schema and not json_equal(instance, schema["const"]):
        raise FirstError(
            path,
            f"must equal constant {schema['const']!r}, got {instance!r}",
        )

    if "enum" in schema and not any(
        json_equal(instance, allowed) for allowed in schema["enum"]
    ):
        raise FirstError(
            path,
            f"must be one of {schema['enum']!r}, got {instance!r}",
        )

    if "type" in schema:
        declared = schema["type"]
        names = [declared] if isinstance(declared, str) else list(declared)
        # Non-finite floats get the dedicated message below; a broad
        # "expected number" would be less helpful there.
        if (
            isinstance(instance, float)
            and not math.isfinite(instance)
            and any(n in ("number", "integer") for n in names)
        ):
            raise FirstError(path, f"must be a finite number, got {instance!r}")
        if not any(type_matches(instance, n) for n in names):
            raise FirstError(
                path,
                f"expected type {' or '.join(names)}, got {json_type_name(instance)}",
            )

    # Numeric bounds apply only to numbers (ignored for other types,
    # e.g. minimum next to type [integer, null] and a null value).
    if is_number_value(instance):
        if "minimum" in schema and instance < schema["minimum"]:
            raise FirstError(path, f"must be >= {schema['minimum']!r}, got {instance!r}")
        if "maximum" in schema and instance > schema["maximum"]:
            raise FirstError(path, f"must be <= {schema['maximum']!r}, got {instance!r}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            raise FirstError(
                path,
                f"must be > {schema['exclusiveMinimum']!r}, got {instance!r}",
            )
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            raise FirstError(
                path,
                f"must be < {schema['exclusiveMaximum']!r}, got {instance!r}",
            )

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            raise FirstError(path, f"string shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            raise FirstError(path, f"string longer than maxLength {schema['maxLength']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise FirstError(
                path,
                f"array has {len(instance)} items, fewer than minItems {schema['minItems']}",
            )
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise FirstError(
                path,
                f"array has {len(instance)} items, more than maxItems {schema['maxItems']}",
            )
        item_schema = schema.get("items")
        if item_schema is not None:
            for index, element in enumerate(instance):
                validate(element, item_schema, root_schema, f"{path}[{index}]")

    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                raise FirstError(path, f"missing required property {key!r}")
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        for key, value in instance.items():
            child_path = f"{path}.{key}"
            if key in properties:
                validate(value, properties[key], root_schema, child_path)
            elif additional is False:
                raise FirstError(child_path, f"additional property {key!r} is not allowed")
            elif isinstance(additional, dict):
                validate(value, additional, root_schema, child_path)
            # additionalProperties True / absent: anything goes (this
            # mirrors serde's default unknown-field ignoring).

    if "allOf" in schema:
        for subschema in schema["allOf"]:
            validate(instance, subschema, root_schema, path)

    if "anyOf" in schema:
        if not any(matches(instance, sub, root_schema) for sub in schema["anyOf"]):
            raise FirstError(path, "does not match any of the anyOf schemas")

    if "oneOf" in schema:
        count = sum(matches(instance, sub, root_schema) for sub in schema["oneOf"])
        if count != 1:
            raise FirstError(
                path, f"must match exactly one oneOf schema, matched {count}"
            )

    if "not" in schema and matches(instance, schema["not"], root_schema):
        raise FirstError(path, "must not match the `not` schema")


def first_error(instance, schema):
    """Return 'path: message' for the first violation, or None if valid."""
    try:
        validate(instance, schema, schema, "$")
        return None
    except FirstError as error:
        return f"{error.path}: {error.message}"


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def schemas_dir():
    return Path(__file__).resolve().parent.parent / "schemas"


def self_test():
    """In-memory accept/reject cases against the bundled schemas."""
    base = schemas_dir()
    try:
        project_schema = load_json(base / "project.schema.json")
        scene_schema = load_json(base / "scene.schema.json")
        save_schema = load_json(base / "save.schema.json")
    except (OSError, ValueError) as error:
        print(f"FAIL self-test setup: cannot load bundled schemas: {error}")
        return 1

    valid_project = {
        "name": "demo",
        "format_version": 1,
        "engine_version": "0.1.0",
        "start_scene": "scenes/main.dabiscene",
    }
    minimal_scene = {
        "name": "s",
        "nodes": [],
        "meshes": [],
        "materials": [],
    }
    legacy_mesh = {
        "name": "m",
        "positions": [[0.0, 0.0, 0.0]],
        "normals": [[0.0, 0.0, 1.0]],
        "indices": [0],
        "bounds_min": [0.0, 0.0, 0.0],
        "bounds_max": [0.0, 0.0, 0.0],
    }
    valid_save = {
        "format_version": 1,
        "scene_source": "scenes/demo.glb",
        "orbit": {"yaw": -2.75, "pitch": 1.25},
        "clip_index": 3,
        "playhead_secs": 12.5,
        "playing": True,
    }
    terrain_base = {
        "size": 32.0,
        "resolution": 32,
        "seed": 1,
        "octaves": 4,
        "base_height": 0.0,
        "amplitude": 4.0,
    }

    def scene_with(**extra):
        doc = {"format_version": 1, "scene": dict(minimal_scene)}
        doc.update(extra)
        return doc

    # Each case: (label, schema, instance, expect_valid)
    cases = [
        # --- project ---
        ("project: valid manifest accepted", project_schema, valid_project, True),
        (
            "project: missing required engine_version rejected",
            project_schema,
            {k: v for k, v in valid_project.items() if k != "engine_version"},
            False,
        ),
        (
            "project: format_version 99 rejected (const 1)",
            project_schema,
            {**valid_project, "format_version": 99},
            False,
        ),
        (
            "project: string format_version rejected (wrong type)",
            project_schema,
            {**valid_project, "format_version": "1"},
            False,
        ),
        (
            "project: unknown extra field accepted (serde ignores it)",
            project_schema,
            {**valid_project, "future_field": True},
            True,
        ),
        # --- scene envelope / CanonicalScene ---
        (
            "scene: minimal legacy scene accepted (serde-default fields omitted)",
            scene_schema,
            scene_with(),
            True,
        ),
        (
            "scene: missing scene rejected",
            scene_schema,
            {"format_version": 1},
            False,
        ),
        (
            "scene: format_version 2 rejected (const 1)",
            scene_schema,
            {**scene_with(), "format_version": 2},
            False,
        ),
        (
            "scene: legacy mesh without uvs/material accepted (#[serde(default)] omitted)",
            scene_schema,
            {
                "format_version": 1,
                "scene": {**minimal_scene, "meshes": [legacy_mesh]},
            },
            True,
        ),
        (
            "scene: mesh missing required positions rejected",
            scene_schema,
            {
                "format_version": 1,
                "scene": {
                    **minimal_scene,
                    "meshes": [
                        {k: v for k, v in legacy_mesh.items() if k != "positions"}
                    ],
                },
            },
            False,
        ),
        (
            "scene: mesh bounds_min wrong arity rejected (exact tuple length)",
            scene_schema,
            {
                "format_version": 1,
                "scene": {
                    **minimal_scene,
                    "meshes": [{**legacy_mesh, "bounds_min": [0.0, 0.0]}],
                },
            },
            False,
        ),
        # --- scene terrain / scripts ---
        (
            "scene: terrain with canonical base_color accepted",
            scene_schema,
            scene_with(terrain={**terrain_base, "base_color": [0.4, 0.8, 0.3, 1.0]}),
            True,
        ),
        (
            "scene: terrain with base_color_factor alias accepted (serde alias)",
            scene_schema,
            scene_with(
                terrain={**terrain_base, "base_color_factor": [0.1, 0.2, 0.3, 1.0]}
            ),
            True,
        ),
        (
            "scene: terrain explicit null accepted (loads as None)",
            scene_schema,
            scene_with(terrain=None),
            True,
        ),
        (
            "scene: terrain missing amplitude rejected",
            scene_schema,
            scene_with(
                terrain={
                    **{k: v for k, v in terrain_base.items() if k != "amplitude"},
                    "base_color": [0.4, 0.8, 0.3, 1.0],
                }
            ),
            False,
        ),
        (
            "scene: scripts with node_name+script_path accepted",
            scene_schema,
            scene_with(
                scripts=[
                    {"node_name": "mover", "script_path": "scripts/mover.luau"}
                ]
            ),
            True,
        ),
        (
            "scene: script missing script_path rejected",
            scene_schema,
            scene_with(scripts=[{"node_name": "mover"}]),
            False,
        ),
        # --- scene nested enums ---
        (
            "scene: texture with SRgb color_space accepted",
            scene_schema,
            {
                "format_version": 1,
                "scene": {
                    **minimal_scene,
                    "textures": [
                        {
                            "name": "base",
                            "source": {
                                "Embedded": {
                                    "bytes": [137, 80],
                                    "mime": "image/png",
                                }
                            },
                            "width": None,
                            "height": None,
                            "color_space": "SRgb",
                        }
                    ],
                },
            },
            True,
        ),
        (
            "scene: texture with bogus color_space rejected (bad enum)",
            scene_schema,
            {
                "format_version": 1,
                "scene": {
                    **minimal_scene,
                    "textures": [
                        {
                            "name": "base",
                            "source": {"External": {"relative_path": "tex.png"}},
                            "width": None,
                            "height": None,
                            "color_space": "CMYK",
                        }
                    ],
                },
            },
            False,
        ),
        (
            "scene: body with Ball shape accepted",
            scene_schema,
            {
                "format_version": 1,
                "scene": {
                    **minimal_scene,
                    "bodies": [
                        {
                            "node": 0,
                            "kind": "Dynamic",
                            "shape": {"Ball": {"radius": 0.25}},
                            "ccd": True,
                        }
                    ],
                },
            },
            True,
        ),
        (
            "scene: body with bogus kind rejected (bad enum)",
            scene_schema,
            {
                "format_version": 1,
                "scene": {
                    **minimal_scene,
                    "bodies": [
                        {
                            "node": 0,
                            "kind": "Kinematic",
                            "shape": {"Ball": {"radius": 0.25}},
                            "ccd": False,
                        }
                    ],
                },
            },
            False,
        ),
        # --- save ---
        ("save: valid with playing accepted", save_schema, valid_save, True),
        (
            "save: valid without playing accepted (reader-optional, defaults false)",
            save_schema,
            {k: v for k, v in valid_save.items() if k != "playing"},
            True,
        ),
        (
            "save: missing orbit rejected",
            save_schema,
            {k: v for k, v in valid_save.items() if k != "orbit"},
            False,
        ),
        (
            "save: orbit missing pitch rejected",
            save_schema,
            {**valid_save, "orbit": {"yaw": 0.7}},
            False,
        ),
        (
            "save: negative playhead_secs rejected (minimum 0)",
            save_schema,
            {**valid_save, "playhead_secs": -1.5},
            False,
        ),
        (
            "save: string clip_index rejected (wrong type)",
            save_schema,
            {**valid_save, "clip_index": "zero"},
            False,
        ),
        (
            "save: string playing rejected (wrong type when present)",
            save_schema,
            {**valid_save, "playing": "yes"},
            False,
        ),
        (
            "save: format_version 99 rejected (const 1)",
            save_schema,
            {**valid_save, "format_version": 99},
            False,
        ),
    ]

    failures = 0
    for label, schema, instance, expect_valid in cases:
        error = first_error(instance, schema)
        actual_valid = error is None
        ok = actual_valid == expect_valid
        if not ok:
            failures += 1
        verdict = "ok" if ok else "MISMATCH"
        detail = "" if ok else f" (got {'valid' if actual_valid else 'invalid: ' + error})"
        print(f"{verdict}: {label}{detail}")
    total = len(cases)
    print(f"self-test: {total - failures}/{total} cases passed")
    return 1 if failures else 0


def main(argv):
    args = argv[1:]
    if args == ["--self-test"]:
        return self_test()
    if "--self-test" in args:
        print("usage: validate_schemas.py --self-test | <instance> <schema> [...]", file=sys.stderr)
        return 2
    if not args or len(args) % 2 != 0:
        print(
            "usage: validate_schemas.py <instance.json> <schema.json> "
            "[<instance.json> <schema.json> ...]\n"
            "       validate_schemas.py --self-test",
            file=sys.stderr,
        )
        return 2

    exit_code = 0
    for index in range(0, len(args), 2):
        instance_path, schema_path = args[index], args[index + 1]
        try:
            instance = load_json(instance_path)
            schema = load_json(schema_path)
        except (OSError, ValueError) as error:
            print(f"FAIL {instance_path}: cannot load JSON ({error})")
            exit_code = 2
            continue
        try:
            error = first_error(instance, schema)
        except ValueError as error:
            print(f"FAIL {instance_path}: invalid schema ({error})")
            exit_code = 2
            continue
        if error is None:
            print(f"PASS {instance_path}")
        else:
            print(f"FAIL {instance_path}: {error}")
            if exit_code == 0:
                exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
