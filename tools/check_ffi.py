#!/usr/bin/env python3
"""Checks 1:1 parameter count and type parity between engine/gpu/src/*.rt unsafe extern "C"
declarations and engine/gpu/shim/*.cu extern "C" definitions.
"""
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Map Rattle FFI parameter types to canonical C types (accounting for slice fat-ptr -> ptr, size_t).
RATTLE_TO_C = {
    '&Allocation': ['const Allocation *'],
    '&mut Allocation': ['Allocation *'],
    '&Packed': ['const Packed *'],
    '&[u8]': ['const uint8_t *', 'size_t'],
    '&mut [u8]': ['uint8_t *', 'size_t'],
    '&[u64]': ['const uint64_t *', 'size_t'],
    '&mut [u64]': ['uint64_t *', 'size_t'],
    '&mut [f32]': ['float *', 'size_t'],
    '&mut i32': ['int32_t *'],
    '&mut u32': ['uint32_t *'],
    '&mut u64': ['uint64_t *'],
    'i32': ['int32_t'],
    'u32': ['uint32_t'],
    'u64': ['uint64_t'],
    'f32': ['float'],
}


def strip_comments(text: str) -> str:
    text = re.sub(r'//.*', '', text)
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.S)
    return text


def norm_c_type(param: str) -> str:
    param = ' '.join(param.strip().split())
    # Remove parameter name at the end, keeping pointers.
    m = re.match(r'^(.+?[\s\*])\s*([A-Za-z_]\w*)$', param)
    if m:
        ty = m.group(1).strip()
    else:
        ty = param
    ty = re.sub(r'\s*\*\s*', ' *', ty)
    return ty


def parse_cu_externs():
    defs = {}
    for path in sorted(glob.glob(os.path.join(ROOT, 'engine/gpu/shim/*.cu'))):
        src = strip_comments(open(path).read())
        for block in re.finditer(r'extern\s+"C"\s*\{', src):
            i = block.end()
            depth = 1
            while i < len(src) and depth > 0:
                if src[i] == '{':
                    depth += 1
                elif src[i] == '}':
                    depth -= 1
                i += 1
            body = src[block.end():i - 1]
            # Top-level functions inside extern "C" { ... }
            j = 0
            while j < len(body):
                m = re.search(r'\b([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{', body[j:])
                if not m:
                    break
                ret, name, params_str = m.group(1), m.group(2), m.group(3)
                params = [norm_c_type(p) for p in params_str.split(',') if p.strip()]
                defs[name] = (ret, params, os.path.relpath(path, ROOT))
                # Skip function body
                k = j + m.end()
                fdepth = 1
                while k < len(body) and fdepth > 0:
                    if body[k] == '{':
                        fdepth += 1
                    elif body[k] == '}':
                        fdepth -= 1
                    k += 1
                j = k
    return defs


def parse_rt_externs():
    decls = {}
    for path in sorted(glob.glob(os.path.join(ROOT, 'engine/gpu/src/*.rt'))):
        src = strip_comments(open(path).read())
        for block in re.finditer(r'unsafe\s+extern\s+"C"\s*\{', src):
            i = block.end()
            depth = 1
            while i < len(src) and depth > 0:
                if src[i] == '{':
                    depth += 1
                elif src[i] == '}':
                    depth -= 1
                i += 1
            body = src[block.end():i - 1]
            for m in re.finditer(
                r'pub\s+(?:safe|unsafe)\s+fn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*->\s*([A-Za-z0-9_]+)',
                body,
                flags=re.S,
            ):
                name, params_str, ret = m.group(1), m.group(2), m.group(3)
                c_params = []
                for raw in params_str.split(','):
                    raw = raw.strip()
                    if not raw:
                        continue
                    _, ty = raw.split(':', 1)
                    ty = ' '.join(ty.strip().split())
                    if ty not in RATTLE_TO_C:
                        raise ValueError(f'Unknown Rattle FFI type {ty!r} in {path}:{name}')
                    c_params.extend(RATTLE_TO_C[ty])
                if name in decls:
                    raise ValueError(f'Duplicate Rattle FFI declaration {name!r} in {path}')
                decls[name] = (ret, c_params, os.path.relpath(path, ROOT))
    return decls


def main():
    cu = parse_cu_externs()
    rt = parse_rt_externs()
    if not rt:
        print('FAILED: no Rattle FFI declarations found')
        sys.exit(1)
    errors = 0
    for name, (rt_ret, rt_params, rt_file) in sorted(rt.items()):
        if name not in cu:
            print(f'ERROR: {name} declared in {rt_file} but missing in engine/gpu/shim/*.cu')
            errors += 1
            continue
        cu_ret, cu_params, cu_file = cu[name]
        expected_ret = RATTLE_TO_C.get(rt_ret, [rt_ret])[0]
        if cu_ret != expected_ret:
            print(f'ERROR: {name} return type mismatch: {rt_file} has {rt_ret}, {cu_file} has {cu_ret}')
            errors += 1
        if rt_params != cu_params:
            print(
                f'ERROR: {name} parameter mismatch:\n'
                f'  {rt_file} ({len(rt_params)} C args): {rt_params}\n'
                f'  {cu_file} ({len(cu_params)} C args): {cu_params}'
            )
            errors += 1
    if errors:
        print(f'FAILED: {errors} FFI mismatch(es)')
        sys.exit(1)
    print(f'OK: {len(rt)} FFI functions match 1:1 between Rattle and CUDA shim')


if __name__ == '__main__':
    main()
