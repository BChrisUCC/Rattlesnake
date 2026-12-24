#!/usr/bin/env python3
"""Checks engine/pictures against other programs' pixels. Usage: check_pictures.py PROGRAM [--damaged N] [--pil PYTHON]
PROGRAM is bazel-bin/tests/pictures/check. It needs numpy, libturbojpeg and cjpeg, which are installed here.
PNG files are written here from known pixels, so what they hold is certain. JPEG files are read by libjpeg-turbo, too. Resized
pictures are compared with PIL's algorithm in numpy, and with --pil also with the PIL that this Python has."""
import atexit, base64, ctypes, os, shutil, struct, subprocess, sys, tempfile, time, zlib
import numpy as np
rng = np.random.default_rng(11); bad = 0; tmp = tempfile.mkdtemp(dir='/dev/shm'); atexit.register(shutil.rmtree, tmp, True); path = lambda n: os.path.join(tmp, n)
def check(name, ok, seen=''):
    global bad; bad += not ok; print('ok    ' if ok else 'FAILED', name, '' if ok else str(seen)[:300], flush=True)

# ---- The program: many jobs in one run
READ, SIZE, BASE64, BILINEAR, BICUBIC, LANCZOS = range(6)
def write_jobs(name, jobs):
    with open(path(name), 'wb') as f:
        for kind, one, two, body in jobs: f.write(struct.pack('<BIII', kind, one, two, len(body)) + body)
def run(jobs):
    write_jobs('in', jobs); subprocess.run([PROGRAM, 'pack', path('in'), path('out')], check=True)
    data, at, out = open(path('out'), 'rb').read(), 0, []
    while at < len(data):
        if data[at]:
            w, h, n = struct.unpack_from('<III', data, at + 1); at += 13; own = data[at:at + n]
            out.append((w, h, np.frombuffer(own, np.uint8).reshape(h, w, 3) if n == w * h * 3 and n else own)); at += n
        else: n, = struct.unpack_from('<I', data, at + 1); out.append(data[at + 5:at + 5 + n].decode()); at += 5 + n
    assert len(out) == len(jobs); return out
def furthest(seen, expected):
    """The largest difference of two pictures, or 999 if one isn't there or has another size."""
    if isinstance(seen, str) or seen[2] is None or isinstance(seen[2], bytes) or seen[2].shape != expected.shape: return 999
    return int(np.abs(seen[2].astype(int) - expected.astype(int)).max())

# ---- Pictures to encode
def scene(w, h, channels=3, noise=6):
    """Slow waves, an edge and some noise, so that a coder has something of everything."""
    y, x = np.mgrid[0:h, 0:w].astype(float); out = np.zeros((h, w, channels))
    for c in range(channels):
        a, b, p, q = rng.uniform(.02, .4, 4); out[..., c] = 128 + 70 * np.sin(a * x + p * 9) * np.cos(b * y + q * 9) + 60 * ((x * p + y * q) % 13 > 6)
    return np.clip(out + rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)

# ---- PNG
def chunk(name, body): return struct.pack('>I', len(body)) + name + body + struct.pack('>I', zlib.crc32(name + body))
CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
def paeth(a, b, c): p = a + b - c; pa, pb, pc = abs(p - a), abs(p - b), abs(p - c); return np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
def rows(samples, depth, step, filters):
    """Packs samples of one pass and filters each row, with a filter from the list or at random."""
    h, w, c = samples.shape
    if not h or not w: return b''
    if depth == 16: raw = samples.astype('>u2').tobytes()
    elif depth == 8: raw = samples.astype(np.uint8).tobytes()
    else:
        bits = (samples.reshape(h, w)[:, :, None] >> np.arange(depth - 1, -1, -1)) & 1; raw = np.packbits(bits.reshape(h, -1).astype(np.uint8), axis=1).tobytes()
    raw = np.frombuffer(raw, np.uint8).reshape(h, -1).astype(int); out = b''; up = np.zeros(raw.shape[1], int)
    for y, own in enumerate(raw):
        left, corner = np.zeros_like(own), np.zeros_like(own); left[step:], corner[step:] = own[:-step], up[:-step]
        f = filters[y % len(filters)] if filters else int(rng.integers(5))
        out += bytes([f]) + ((own - [0, left, up, (left + up) // 2, paeth(left, up, corner)][f]) & 255).astype(np.uint8).tobytes(); up = own
    return out
PASSES = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
def png(samples, colour, depth, interlaced=False, extra=(), level=6, strategy=0, parts=1, filters=None):
    h, w, c = samples.shape; step = max(1, c * depth // 8)
    raw = b''.join(rows(samples[y::dy, x::dx], depth, step, filters) for x, y, dx, dy in (PASSES if interlaced else [(0, 0, 1, 1)]))
    z = zlib.compressobj(level, zlib.DEFLATED, 15, 9, strategy); data = z.compress(raw) + z.flush(); cut = len(data) // parts + 1
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, depth, colour, 0, 0, interlaced)) + b''.join(chunk(*e) for e in extra)
            + b''.join(chunk(b'IDAT', data[i:i + cut]) for i in range(0, len(data), cut)) + chunk(b'IEND', b''))
def on_white(rgb, alpha): return ((rgb.astype(int) * alpha + 255 * (255 - alpha.astype(int))) * 2 + 255) // 510
def png_case(colour, depth, w, h, clear, **more):
    """A file, and the pixels that it stands for by the standard."""
    c, top = CHANNELS[colour], (1 << depth) - 1
    s = rng.integers(0, top + 1, (h, w, c)) if rng.random() < .5 else (scene(w, h, c).astype(int) * 257 >> 16 - depth)
    extra = [(b'gAMA', struct.pack('>I', 45455))]; eight = lambda v: v >> 8 if depth == 16 else v * 255 // top
    if colour == 3:
        count = int(rng.integers(1, top + 2)); s %= count; palette = rng.integers(0, 256, (count, 3)); alpha = np.full(count, 255)
        extra.append((b'PLTE', palette.astype(np.uint8).tobytes()))
        if clear: n = int(rng.integers(1, count + 1)); alpha[:n] = rng.integers(0, 256, n); extra.append((b'tRNS', alpha[:n].astype(np.uint8).tobytes()))
        out = on_white(palette, alpha[:, None])[s[..., 0]]
    else:
        out = eight(s[..., :3] if c >= 3 else s[..., :1]); out = np.repeat(out, 3 // out.shape[2], 2)
        if colour in (4, 6): out = on_white(out, eight(s[..., -1:]))
        elif clear:
            key = s[int(rng.integers(h)), int(rng.integers(w))]; extra.append((b'tRNS', key.astype('>u2').tobytes())); out = np.where((s == key).all(2)[..., None], 255, out)
    return png(s, colour, depth, extra=extra, **more), out.astype(np.uint8)
def check_png():
    jobs, expected, names = [], [], []
    for colour, depths in {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}.items():
        for depth in depths:
            for interlaced in (False, True):
                for clear in ((False, True) if colour in (0, 2, 3) else (False,)):
                    for i in range(8):
                        w, h = (int(v) for v in (rng.integers(1, 10, 2) if i < 4 else rng.integers(10, 90, 2)))
                        file, out = png_case(colour, depth, w, h, clear, interlaced=interlaced, level=(6, 0, 1, 9)[i % 4], strategy=(0, 0, 4, 2, 0, 1, 3, 0)[i], parts=1 + i % 3)
                        jobs.append((READ, w * h, 0, file)); expected.append(out); names.append(f'colour type {colour}, {depth} bits' + ', interlaced' * interlaced + ', transparent' * clear)
    worst = {}
    for name, seen, out in zip(names, run(jobs), expected): worst[name] = max(worst.get(name, 0), furthest(seen, out))
    wrong = {n: d for n, d in worst.items() if d}; check(f'PNG: {len(jobs)} files of {len(worst)} sorts, the largest difference is {max(worst.values())}', not wrong, wrong)
    return [j[3] for j in jobs if len(j[3]) < 9000]

# ---- JPEG, with libjpeg-turbo's own library
T = ctypes.CDLL('libturbojpeg.so.0'); T.tj3InitVersion.restype = T.tj3GetErrorStr.restype = ctypes.c_void_p
QUALITY, SUBSAMP, WIDTH, HEIGHT, PRECISION, SPACE, OPTIMIZE, PROGRESSIVE, ARITHMETIC, LOSSLESS, BY_BLOCKS, BY_ROWS = 3, 4, 5, 6, 7, 8, 11, 12, 14, 15, 18, 19
S444, S422, S420, GRAY, S440, S411, S441, S410, S24 = range(9); RGB, YCC, ONE, CMYK, YCCK = range(5); AS_RGB, AS_GRAY, AS_CMYK = 0, 6, 11
def handle(kind): return ctypes.c_void_p(T.tj3InitVersion(kind, 3002000))
def problem(h): return ctypes.string_at(T.tj3GetErrorStr(h)).decode()
def jpeg(pixels, **params):
    h, w, c = pixels.shape; handle_ = handle(0)
    for name, value in params.items():
        if T.tj3Set(handle_, globals()[name], value): raise ValueError(f'{name} {value}: {problem(handle_)}')
    buffer, size = ctypes.c_void_p(), ctypes.c_size_t(); deep = params.get('PRECISION', 8) > 8
    call = T.tj3Compress12 if deep else T.tj3Compress8; data = (pixels.astype(np.int16) << 4 if deep else pixels).tobytes()
    if call(handle_, data, w, 0, h, {1: AS_GRAY, 3: AS_RGB, 4: AS_CMYK}[c], ctypes.byref(buffer), ctypes.byref(size)): raise ValueError(problem(handle_))
    out = ctypes.string_at(buffer, size.value); T.tj3Free(buffer); T.tj3Destroy(handle_); return out
def turbo(file):
    """What libjpeg-turbo reads, with CMYK brought to RGB as its programs and PIL do it."""
    own = handle(1)
    if T.tj3DecompressHeader(own, file, ctypes.c_size_t(len(file))): raise ValueError(problem(own))
    w, h, space = (T.tj3Get(own, p) for p in (WIDTH, HEIGHT, SPACE)); four = space in (CMYK, YCCK); out = np.empty((h, w, 4 if four else 3), np.uint8)
    if T.tj3Decompress8(own, file, ctypes.c_size_t(len(file)), out.ctypes.data_as(ctypes.c_void_p), 0, AS_CMYK if four else AS_RGB): raise ValueError(problem(own))
    T.tj3Destroy(own); return (out[..., :3].astype(int) * out[..., 3:] * 2 + 255).__floordiv__(510).astype(np.uint8) if four else out
def cjpeg(pixels, *options):
    h, w, c = pixels.shape; head = f'P{6 if c == 3 else 5}\n{w} {h}\n255\n'.encode()
    return subprocess.run(['cjpeg', *options], input=head + pixels.tobytes(), capture_output=True, check=True).stdout
def segments(file):
    """The parts of a file: marker, body, and the data after a scan's header."""
    at = 2; out = []
    while file[at + 1] != 0xd9:
        size, = struct.unpack_from('>H', file, at + 2); end = stop = at + 2 + size
        if file[at + 1] == 0xda:
            while not (file[stop] == 255 and file[stop + 1] not in (0, *range(0xd0, 0xd8))): stop += 1
        out.append((file[at + 1], file[at + 4:end], file[end:stop])); at = stop
    return out
def joined(parts): return b'\xff\xd8' + b''.join(bytes([255, m]) + struct.pack('>H', len(b) + 2) + b + d for m, b, d in parts) + b'\xff\xd9'
def odd_factors(w, h, factors):
    """A file of three scans, whose factors don't divide each other, from three grey files. libjpeg refuses it, so its pixels are worked out here."""
    most = [max(f[i] for f in factors) for i in (0, 1)]; parts, planes = [], []
    for i, f in enumerate(factors):
        cw, ch = -(-w * f[0] // most[0]), -(-h * f[1] // most[1]); grey = jpeg(scene(cw, ch, 1), QUALITY=80, SUBSAMP=GRAY, SPACE=ONE); planes.append(turbo(grey)[..., 0])
        own = segments(grey); quant = next(b for m, b, _ in own if m == 0xdb); codes = [(m, b, d) for m, b, d in own if m == 0xc4]
        if i == 0: parts += [(0xdb, quant, b''), (0xc0, struct.pack('>BHHB', 8, h, w, 3) + b''.join(bytes([k + 1, a << 4 | b, 0]) for k, (a, b) in enumerate(factors)), b'')]
        parts += codes + [(0xda, bytes([1, i + 1, 0, 0, 63, 0]), next(d for m, _, d in own if m == 0xda))]
    y, x = np.mgrid[0:h, 0:w]; Y, B, R = (p[y * f[1] // most[1], x * f[0] // most[0]].astype(int) for p, f in zip(planes, factors)); B, R = B - 128, R - 128
    out = np.stack([Y + (91881 * R + 32768 >> 16), Y + (-22554 * B - 46802 * R + 32768 >> 16), Y + (116130 * B + 32768 >> 16)], 2)
    return joined(parts), np.clip(out, 0, 255).astype(np.uint8)
def exif(turn, big, kind=3):
    e = '>' if big else '<'; value = struct.pack(e + 'HH', turn, 0) if kind == 3 else struct.pack(e + 'I', turn)
    body = (b'MM\0*' if big else b'II*\0') + struct.pack(e + 'I', 8) + struct.pack(e + 'H', 2) + struct.pack(e + 'HHI', 0x10f, 2, 4) + b'abc\0' + struct.pack(e + 'HHI', 0x112, kind, 1) + value
    body = b'Exif\0\0' + body + bytes(4); return b'\xff\xe1' + struct.pack('>H', len(body) + 2) + body
TURNS = [lambda p: p, lambda p: p[:, ::-1], lambda p: p[::-1, ::-1], lambda p: p[::-1], lambda p: p.transpose(1, 0, 2), lambda p: np.rot90(p, -1), lambda p: p[::-1, ::-1].transpose(1, 0, 2), lambda p: np.rot90(p)]
def check_jpeg():
    files = {}
    def add(name, file, expected=None): files.setdefault(name, []).append((file, turbo(file) if expected is None else expected))
    size = lambda i: tuple(int(v) for v in (rng.integers(1, 20, 2) if i % 2 else rng.integers(20, 100, 2)))
    for samp, name in enumerate(('4:4:4', '4:2:2', '4:2:0', 'grey', '4:4:0', '4:1:1', '4:4:1', '4:1:0', '2x4')):
        for kind in ('baseline', 'progressive'):
            for i in range(30):
                more = dict(QUALITY=int(rng.choice([5, 30, 60, 75, 90, 95, 100])), SUBSAMP=samp, PROGRESSIVE=int(kind == 'progressive'), OPTIMIZE=i // 2 % 2)
                if i % 3 == 1: more[('BY_BLOCKS', 'BY_ROWS')[i // 3 % 2]] = int(rng.integers(1, 6))
                w, h = size(i)
                if name == 'grey': more['SPACE'] = ONE
                add(f'{kind} {name}', jpeg(scene(w, h), **more))
    for space, name in ((RGB, 'RGB'), (CMYK, 'CMYK'), (YCCK, 'YCCK')):
        for i in range(24):
            w, h = size(i); add(name, jpeg(scene(w, h, 3 if space == RGB else 4), QUALITY=85, SUBSAMP=S420 if space == YCCK and i % 4 > 1 else S444, SPACE=space, PROGRESSIVE=i % 3 % 2))
    factors = [f'{a}x{b}' for a in (1, 2, 3, 4) for b in (1, 2, 3, 4)]; script = path('scans'); open(script, 'w').write('0;\n2;\n1;\n')
    for i, f in enumerate(factors + ['2x2,1x1,2x1', '1x1,2x2,1x2', '4x2,2x1,1x2', '1x2,1x1,1x1', '4x1,1x1,2x1', '2x1,1x1,2x1', '1x4,1x2,1x1', '4x2,2x2,4x1']):
        for j in range(3):
            w, h = size(j + i); full = f if ',' in f else f + ',1x1,1x1'; large = sum(int(v[0]) * int(v[2]) for v in full.split(',')) > 10   # too many blocks for one scan
            add('any factors', cjpeg(scene(w, h), '-sample', full, *(['-scans', script] if j == 2 or large else ['-progressive'] if j == 1 else []), '-quality', '90'))
    add('grey with factors 2x2', cjpeg(scene(37, 21, 1), '-sample', '2x2')); add('16-bit steps', cjpeg(scene(50, 40), '-quality', '1'))
    for f in ([(3, 1), (2, 1), (1, 1)], [(3, 3), (2, 2), (2, 1)], [(4, 3), (3, 2), (1, 1)], [(1, 1), (3, 2), (2, 3)]):
        for _ in range(3): w, h = size(0); add('factors that do not divide', *odd_factors(w, h, f))
    for turn in range(1, 9):
        for i in range(4):
            file = jpeg(scene(33 + i, 20), QUALITY=90, SUBSAMP=S420); add('turned by EXIF', file[:2] + exif(turn, i % 2, (3, 3, 4, 4)[i]) + file[2:], TURNS[turn - 1](turbo(file)))
    plain = jpeg(scene(40, 30), QUALITY=90, SUBSAMP=S420); whole = turbo(plain)
    for name, file in {'no end marker': plain[:-2], 'data after the end': plain + b'more', 'fill bytes before a marker': plain[:2] + b'\xff\xff\xff' + plain[2:], 'EXIF without sense': plain[:2] + exif(9, 1) + plain[2:],
                       'an EXIF list outside': plain[:2] + b'\xff\xe1\0\x12Exif\0\0II*\0\xff\xff\xff\xff\0\0' + plain[2:]}.items(): add('odd but whole', file, whole)
    no_marks = lambda file, ids: joined([(m, b if m not in (0xc0, 0xda) else bytes(ids.get(v, v) if (i >= 6 and (i - 6) % 3 == 0 if m == 0xc0 else i in (1, 3, 5)) else v for i, v in enumerate(b)), d) for m, b, d in segments(file) if m not in (0xe0, 0xee)])
    for pixels, space, ids in ((scene(20, 20), YCC, {}), (scene(20, 20), RGB, {}), (scene(20, 20), YCC, {1: 7, 2: 8, 3: 9}), (scene(20, 20), RGB, {82: 1, 71: 2, 66: 3})): add('channels named by nothing but numbers', no_marks(jpeg(pixels, QUALITY=90, SUBSAMP=S444, SPACE=space), ids))
    order = [(name, *f) for name, own in files.items() for f in own]; worst = {}
    for (name, _, expected), seen in zip(order, run([(READ, e.shape[0] * e.shape[1], 0, f) for _, f, e in order])): worst.setdefault(name, []).append(furthest(seen, expected))
    for name, all_ in worst.items(): check(f'JPEG, {name}: {len(all_)} files, the largest difference is {max(all_)}', max(all_) <= 1, all_)
    return [f for _, f, _ in order if len(f) < 9000]

# ---- What has to be refused, and why
def check_refused():
    small = scene(24, 16); good, plain = png_case(2, 8, 24, 16, False)[0], jpeg(small, QUALITY=80, SUBSAMP=S420); more = lambda **m: jpeg(small, QUALITY=80, SUBSAMP=S420, **m)
    grey = scene(24, 16, 1); head = lambda w, h, depth=8, colour=2, *rest: b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, depth, colour, *(rest or (0, 0, 0))))
    at = plain.index(b'\xff\xc0'); size = lambda h, w: plain[:at + 5] + struct.pack('>HH', h, w) + plain[at + 9:]; frame = lambda m: plain[:at + 1] + bytes([m]) + plain[at + 2:]
    data = lambda body: head(4, 4) + chunk(b'IDAT', body) + chunk(b'IEND', b''); raw = bytes(13 * 4); bits = lambda file, i, v: file[:i] + bytes([file[i] ^ v]) + file[i + 1:]
    scans = segments(plain); many = joined(scans + [scans[-1]] * 300)
    cases = [('empty', b'', 'neither'), ('text', b'hello, world', 'neither'), ('GIF', b'GIF89a' + bytes(50), 'neither'),
        ('a PNG of too many pixels', head(1 << 30, 1 << 30), 'too many pixels'), ('a PNG just too large', good, 'too many pixels', 24 * 16 - 1), ('a JPEG just too large', plain, 'too many pixels', 24 * 16 - 1),
        ('a JPEG that says it is large', size(65535, 65535), 'too many pixels'), ('a large PNG with little data', head(4096, 4096) + chunk(b'IDAT', zlib.compress(bytes(999))) + chunk(b'IEND', b''), 'too early'),
        ('a PNG with no width', head(0, 5), 'no pixels'), ('a PNG of 3 bits', head(5, 5, 3, 0), 'bit depth'), ('a PNG of color type 5', head(5, 5, 8, 5), 'color type'), ('a PNG of another method', head(5, 5, 8, 2, 1, 0, 0), 'method'),
        ('a PNG cut off', good[:-30], 'too early'), ('a PNG with no data', head(5, 5) + chunk(b'IEND', b''), 'too early'), ('a wrong CRC', bits(good, len(good) - 20, 1), 'checksum'),
        ('a wrong Adler sum', data(zlib.compress(raw)[:-1] + b'x'), 'checksum'), ('too much in a PNG', data(zlib.compress(raw + b'x')), 'more data'), ('too little in a PNG', data(zlib.compress(raw[1:])), 'too early'),
        ('a filter that is none', data(zlib.compress(b'\x05' + raw[1:])), 'damaged'), ('no palette', head(4, 4, 8, 3) + chunk(b'IDAT', zlib.compress(bytes(20))) + chunk(b'IEND', b''), 'palette'), ('an unknown part', head(4, 4) + chunk(b'ABCD', b''), "isn't known"),
        ('a distance too far back', data(b'\x78\x9c' + bytes([0x4b, 0x04, 0x12, 0x00])), 'damaged'), ('arithmetic coding', more(ARITHMETIC=1), 'arithmetic'), ('progressive arithmetic coding', more(ARITHMETIC=1, PROGRESSIVE=1), 'arithmetic'),
        ('a lossless JPEG', jpeg(small, LOSSLESS=1, SUBSAMP=S444, SPACE=RGB), 'lossless'), ('12 bits', jpeg(small, QUALITY=80, SUBSAMP=S420, PRECISION=12), '8 bits'), ('a hierarchical JPEG', frame(0xc5), 'hierarchical'),
        ('a height that comes later', size(0, 24), 'height'), ('a JPEG with no width', size(16, 0), 'no pixels'), ('a JPEG cut off', plain[:len(plain) * 2 // 3], 'too early'), ('a JPEG that ends in its header', plain[:300], 'too early'),
        ('no scan', joined([p for p in segments(plain) if p[0] != 0xda]), 'too early'), ('no codes', joined([p for p in segments(plain) if p[0] != 0xc4]), 'damaged'), ('no steps', joined([p for p in segments(plain) if p[0] != 0xdb]), ''),
        ('two channels', plain[:at + 9] + b'\x02' + plain[at + 10:], 'channels'), ('a factor of 5', bits(plain, at + 11, 0x70), 'damaged'), ('too many scans', many, 'scans'), ('a second frame', joined(scans + scans), 'damaged')]
    for (name, _, text, *_), seen in zip(cases, run([(READ, (c[3] if len(c) > 3 else 1 << 24), 0, c[1]) for c in cases])):
        if not (isinstance(seen, str) and text in seen): check(f'refused: {name}', False, seen)
    check(f'{len(cases)} files are refused, each for its reason', True)
    seen = run([(SIZE, 0, 0, f) for f in (good, plain[:at + 60] + plain[at + 60:], plain[:2] + exif(6, 1) + plain[2:], good[:40])]); check('sizes from the header alone', [s[:2] for s in seen] == [(24, 16), (24, 16), (16, 24), (24, 16)], seen)

def check_base64():
    texts = [bytes(rng.integers(0, 256, n, np.uint8)) for n in [*range(40), 1000, 4097]]; good = [f(t) for t in texts for f in (base64.b64encode, base64.urlsafe_b64encode, lambda t: base64.b64encode(t).rstrip(b'='))]
    wrong = [b'A', b'AAAAA', b'AA=A', b'A===', b'AA=', b'AAA==', b'AAAA=', b'AAAA==', b'A A=', b'AAA\n', b'AA*A', b'=', b'==', b'\xff\xff\xff\xff', b'AAA\0']
    seen = run([(BASE64, 0, 0, t) for t in good + wrong]); ok = all(not isinstance(s, str) and s[2] == texts[i // 3] for i, s in enumerate(seen[:len(good)]))
    check(f'base64: {len(good)} texts read and {len(wrong)} refused', ok and all(isinstance(s, str) for s in seen[len(good):]), seen[len(good):])

# ---- Resizing, as in PIL's Resample.c
def weights(n, m, kind):
    def f(x):
        x = abs(x)
        if kind == 2: return np.sinc(x) * np.sinc(x / 3) if x < 3 else 0.0
        if not kind: return 1.0 - x if x < 1 else 0.0
        return ((-0.5 + 2) * x - (-0.5 + 3)) * x * x + 1 if x < 1 else (((x - 5) * x + 8) * x - 4) * -0.5 if x < 2 else 0.0
    scale = n / m; wide = max(scale, 1.0); reach = (1.0, 2.0, 3.0)[kind] * wide; out = np.zeros((m, n), np.int64); step = 1.0 / wide
    for i in range(m):
        middle = (i + .5) * scale; a = max(int(middle - reach + .5), 0); b = min(int(middle + reach + .5), n); w = [f((x - middle + .5) * step) for x in range(a, b)]; total = 0.0
        for v in w: total += v
        out[i, a:b] = [int((-.5 if v < 0 else .5) + v * (1 << 22)) for v in (v / total if total else v for v in w)]
    return out
def resized(p, w, h, kind):
    # Pillow 13 goes down first if this holds. That isn't in its older Resample.c, but was found by comparing with it.
    byte = lambda s: np.clip(s + (1 << 21) >> 22, 0, 255); p = p.astype(np.int64); lost = p.shape[0] - h; down_first = lost > 0 and lost > 2 * (p.shape[1] - w)
    for down in (down_first, not down_first):
        if down and h != p.shape[0]: p = byte(np.einsum('yi,ixc->yxc', weights(p.shape[0], h, kind), p))
        if not down and w != p.shape[1]: p = byte(np.einsum('xi,yic->yxc', weights(p.shape[1], w, kind), p))
    return p.astype(np.uint8)
PIL = '''import sys, numpy as np
from PIL import Image
d = np.load(sys.argv[1]); n = len(d.files) // 2
np.savez(sys.argv[2], *[np.asarray(Image.fromarray(d[f'arr_{2*i}']).resize((int(d[f'arr_{2*i+1}'][0]), int(d[f'arr_{2*i+1}'][1])), [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS][int(d[f'arr_{2*i+1}'][2])])) for i in range(n)])'''
def check_resize(python):
    sizes = [(1, 1, 5, 7), (9, 7, 1, 1), (3, 200, 200, 3), (100, 80, 100, 80), (100, 80, 100, 33), (100, 80, 37, 80), (640, 360, 224, 224), (224, 224, 640, 360), (301, 199, 300, 200), (17, 1000, 40, 28), (108, 240, 63, 140), (240, 108, 140, 63), (60, 120, 45, 90), (60, 120, 45, 89)]
    sizes += [tuple(int(v) for v in rng.integers(1, 260, 4)) for _ in range(60)]; cases = [(scene(w, h) if i % 4 else rng.integers(0, 256, (h, w, 3), np.uint8), a, b, i % 3) for i, (w, h, a, b) in enumerate(sizes + sizes[:10][::-1])]
    seen = run([((BILINEAR, BICUBIC, LANCZOS)[c], a, b, struct.pack('<II', p.shape[1], p.shape[0]) + p.tobytes()) for p, a, b, c in cases]); mine = [resized(*c) for c in cases]
    far = [furthest(s, m) for s, m in zip(seen, mine)]; check(f"resizing: {len(cases)} pictures, the largest difference from PIL's algorithm is {max(far)}", max(far) == 0, far)
    if python:
        np.savez(path('pil.npz'), *[v for p, a, b, c in cases for v in (p, np.array([a, b, c]))]); subprocess.run([python, '-B', '-c', PIL, path('pil.npz'), path('by_pil.npz')], check=True); d = np.load(path('by_pil.npz'))
        far = [furthest(s, d[f'arr_{i}']) for i, s in enumerate(seen)]; check(f'resizing: the largest difference from PIL itself is {max(far)}', max(far) == 0, far)
    odd = run([(BICUBIC, 0, 5, struct.pack('<II', 2, 2) + bytes(12)), (BICUBIC, 5, 5, struct.pack('<II', 2, 2) + bytes(11)), (BICUBIC, 5, 5, struct.pack('<II', 0, 2)), (BICUBIC, 0xffffffff, 0xffffffff, struct.pack('<II', 1, 1) + bytes(3))])
    check('sizes that make no sense are refused', all(isinstance(s, str) for s in odd), odd)

def check_speed():
    p = scene(1920, 1080, noise=3); files = {}
    files['JPEG 4:2:0'] = jpeg(p, QUALITY=90, SUBSAMP=S420); files['JPEG 4:4:4'] = jpeg(p, QUALITY=90, SUBSAMP=S444); files['progressive JPEG 4:2:0'] = jpeg(p, QUALITY=90, SUBSAMP=S420, PROGRESSIVE=1)
    small = p[::4, ::4].repeat(4, 0).repeat(4, 1); files['PNG'] = png(small, 2, 8, filters=[4, 1, 2, 3])
    for name, file in files.items():
        open(path('one'), 'wb').write(file); size, read, resize = subprocess.run([PROGRAM, 'time', path('one'), '7'], capture_output=True, text=True, check=True).stdout.split()
        check(f'{name} of {size} and {len(file) >> 10} KiB: read in {read} ms, and resized to 1024x576 in {resize} ms', float(read) < 100)

def main():
    global PROGRAM; PROGRAM = sys.argv[1]; option = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
    start = time.time(); pngs = check_png(); jpegs = check_jpeg(); check_refused(); check_base64(); check_resize(option('--pil', None)); check_speed()
    count = int(option('--damaged', 100000)); keep = lambda all_, n: [all_[i] for i in rng.permutation(len(all_))[:n]]; write_jobs('seeds', [(READ, 0, 0, f) for f in keep(pngs, 250) + keep(jpegs, 450)])
    runs = [subprocess.Popen([PROGRAM, 'damage', path('seeds'), str(count // 8), str(977 * i + 5)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for i in range(8)]
    outs = [(r.communicate()[0], r.returncode) for r in runs]; first = outs[0][0].splitlines()
    check(f'damaged files, in each of 8 runs: {first[0] if first else ""}', all(code == 0 for _, code in outs), [(c, o[-200:]) for o, c in outs if c])
    if '--reasons' in sys.argv: print('\n'.join(first[1:]))
    print(f'{"FAILED" if bad else "all right"}, in {time.time() - start:.0f} s'); sys.exit(bool(bad))
if __name__ == '__main__': main()
