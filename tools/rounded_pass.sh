#!/bin/bash
# Builds a copy of the Qwen4 pass that rounds the inputs of products to 8 bits, as llama.cpp's CPU kernels do, to see how
# much of the difference to llama.cpp that explains. Leaves the program at tests/golden/rounded_pass.
set -euo pipefail
cd "$(dirname "$0")/.."
copy=tests/rounded
trap 'rm -rf "$copy"' EXIT
rm -rf "$copy"; mkdir -p "$copy"; cp -r engine/qwen4 "$copy/qwen4"; cp -r tests/qwen4 "$copy/pass"
sed -i "s|\"//engine/qwen4\"|\"//$copy/qwen4\"|" "$copy/pass/BUILD.bazel"
python3 - "$copy/qwen4/src/matrix.rt" <<'P'
import sys
p = sys.argv[1]; s = open(p).read()
def change(old, new, count=None):
    global s
    assert old in s, old
    s = s.replace(old, new)
change('use kernels::{Factor, decode, multiply};', '''use kernels::{decode, multiply};

/// A vector, and what llama.cpp makes of it before a product: 8-bit numbers with a scale for each 256 or 32.
pub struct Factor {
    exact: kernels::Factor,
    by_256: kernels::Factor,
    by_32: kernels::Factor,
}

fn nearest(x: f32) -> f32 {
    x.round_ties_even()
}

impl Factor {
    pub fn new(x: Vec<f32>) -> Factor {
        let mut by_256 = x.clone();
        if x.len() % 256 == 0 {
            for block in by_256.chunks_exact_mut(256) {
                let mut most = 0.0f32;
                for &x in block.iter() {
                    if x.abs() > most.abs() {
                        most = x;
                    }
                }
                if most != 0.0 {
                    let scale = -127.0 / most;
                    for x in block {
                        *x = nearest(scale * *x).min(127.0) * (1.0 / scale);
                    }
                }
            }
        }
        let mut by_32 = x.clone();
        if x.len() % 32 == 0 {
            for block in by_32.chunks_exact_mut(32) {
                let mut most = 0.0f32;
                for &x in block.iter() {
                    most = most.max(x.abs());
                }
                if most != 0.0 {
                    let scale = 127.0 / most;
                    let step = half::round_to_half(most / 127.0);
                    for x in block {
                        *x = nearest(*x * scale) * step;
                    }
                }
            }
        }
        Factor { exact: kernels::Factor::new(x), by_256: kernels::Factor::new(by_256), by_32: kernels::Factor::new(by_32) }
    }
}

mod half {
    /// The nearest number that FP16 has, for sizes that are normal there.
    pub fn round_to_half(x: f32) -> f32 {
        let step = 2.0f32.powi(x.log2().floor() as i32 - 10);
        (x / step).round_ties_even() * step
    }
}
''')
change('multiply(self.quant, self.row(row), x).expect', '''multiply(self.quant, self.row(row), match self.quant {
            Quant::F32 | Quant::F16 | Quant::Bf16 => &x.exact,
            Quant::Q8_0 | Quant::Iq4Nl | Quant::Mxfp4 => &x.by_32,
            _ => &x.by_256,
        }).expect''')
open(p, 'w').write(s)
P
tools/build.sh --jobs=2 "//$copy/pass:pass"
mkdir -p tests/golden; cp -f "bazel-bin/$copy/pass/pass" tests/golden/rounded_pass
