"""Whether a value follows a JSON schema, for the words that the checks use. Shared by check_grammar.py and check_shapes.py."""
import re

def valid(s, v, root):
    """Whether a value follows a schema, for the words that the schemas here have."""
    if s is True: return True
    if s is False: return False
    if '$ref' in s:
        to = root
        for part in s['$ref'].split('/')[1:]: to = to[part]
        if not valid(to, v, root): return False
    is_number = isinstance(v, (int, float)) and not isinstance(v, bool)
    kinds = dict(null=v is None, boolean=isinstance(v, bool), integer=is_number and float(v).is_integer(), number=is_number, string=isinstance(v, str), array=isinstance(v, list), object=isinstance(v, dict))
    if 'type' in s and not any(kinds[t] for t in (s['type'] if isinstance(s['type'], list) else [s['type']])): return False
    if 'enum' in s and not any(type(v) is type(e) and v == e for e in s['enum']): return False
    if 'const' in s and v != s['const']: return False
    if 'allOf' in s and not all(valid(o, v, root) for o in s['allOf']): return False
    if 'anyOf' in s and not any(valid(o, v, root) for o in s['anyOf']): return False
    if is_number and not (s.get('minimum', v) <= v <= s.get('maximum', v) and v > s.get('exclusiveMinimum', -float('inf')) and v < s.get('exclusiveMaximum', float('inf'))): return False
    if isinstance(v, str):
        if not s.get('minLength', 0) <= len(v) <= s.get('maxLength', len(v)): return False
        if 'pattern' in s and not re.search(s['pattern'], v): return False
    if isinstance(v, list):
        if not s.get('minItems', 0) <= len(v) <= s.get('maxItems', len(v)): return False
        first = s.get('prefixItems', [])
        if not all(valid(o, x, root) for o, x in zip(first, v)) or not all(valid(s.get('items', True), x, root) for x in v[len(first):]): return False
    if isinstance(v, dict):
        if not s.get('minProperties', 0) <= len(v) or any(n not in v for n in s.get('required', [])): return False
        own = s.get('properties', {})
        if not all(valid(own.get(n, s.get('additionalProperties', True)), x, root) for n, x in v.items()): return False
    return True
