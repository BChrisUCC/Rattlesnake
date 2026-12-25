# Rattle cheat sheet

Read this at the start of each session, and extend it. Rattle is at commit `3237c1496` in `/mnt/Stuff/rattle`.
Paths start there. **Status column:** C means that we compiled or ran it here, D means that it is copied from the
cited document or source file and has not been compiled here yet. Upgrade D to C as snippets are built.
Our own compiled example is `tests/rattle_smoke`. Run `tools/check_rattle.sh` to prove it and to see two planted bugs refused.

## Commands
| Task | Command | Source | |
|---|---|---|---|
| Prove and build | `bazel build //PACKAGE:NAME`, exit 0 is the verdict | `skills/rattle/SKILL.md` |C |
| Recheck while editing | `bazel run //PACKAGE:NAME.dev -- --only PREFIX` (no verdict, skips tests) | same |C |
| Tests | `bazel test //PACKAGE:NAME_test` | `rattle/README.md` |C |
| Build without proofs | `build/rattle build --unproved --crate-name N --output OUT --library-crates core,os,access,heap,global,alloc,std C=PATH.rti... N=src/main.rt,core,std`. Also `-O3`, `--incremental`, `--watch` | `rattle/README.md`, "Building without proofs" |C |
| Fast binary | in the rule: `o3 = True, whole_program = True` | `rattle/bazel/rules.bzl`, `app/BUILD.bazel` | C |
| Check AnTT alone | `antt check src` (0 accepted, 1 refused, 2 wrong call, 3 limit). `--allow-holes FILE` while working, `--no-cache` for a full check | `skills/antt/SKILL.md`, `tools/check_antt.sh` | C |

An unproved build checks **no** index, overflow or bounds, so even safe code can corrupt memory. Never ship or
fuzz one as if it were checked.

## A crate
```
src/main.rt or src/lib.rt     code and contracts
specs/Lib.antt                definitions that contracts use (`abbrev pub`)
proofs/Lib.antt               answers to goals, default tactic
proofs/Invariants.antt        loop invariants and measures
BUILD.bazel                   load("@rattle//bazel:rules.bzl", "rattle_binary")
                              rattle_binary(name = "program", deps = ["@rattle//library/std"])
```
Our own module needs `MODULE.bazel` with `bazel_dep(name = "rattle")` and a `local_path_override` to the `rattle/`
folder (`rattle/tests/outside`, our `MODULE.bazel`). C

## Language, where it differs from Rust (`rattle/docs/GUIDE.md`) D, and C for `wrapping_add`, `#[derive(Drop)]`, `#![targets(..)]` and `#![dialect(Rust)]`
- `+ - * / % << >> a[i] as` are proof goals and have **no run-time check**. Use `wrapping_add` and the like to opt out.
- `f32`/`f64` operators must be proved not to give NaN. Use `MaybeNan<f32>` or `Simd` where NaN may occur.
- Types are linear by default. Write `#[derive(Drop)]`, or `T: Drop` on a parameter.
- A panic kills the process with SIGILL and runs no destructor. A stack overflow is SIGTRAP.
- `std::panic::set_hook` works, but its hook only runs for `panic!`, `assert!`, `expect` and `Result::unwrap` in the Rust dialect, not for a bad index, an overflow or `Option::unwrap` (C). A signal handler in C sees them all (`engine/watch/shim/crash.c`).
- `include_str!("file")` works for files under `src/`, `include_bytes!` doesn't exist. A static can't hold a `std::fs::File`, also not within a `Mutex`: "a type here has ghost parameters" (C).
- `usize` may have 32 bits unless the crate has `#![targets("x86_64-linux")]`.
- `#![dialect(Rust)]` or a `.rs` file gives panicking arithmetic and an unconfined default.
- Missing: `static mut`, `union`, `repr(packed)`, `asm!`, `core::arch`, `include_bytes!`, procedural macros, build
  scripts, a package manager, and in the standard library `mmap` and `io_uring`.
- `thread_local!`, or a static like `AtomicUsize::new(0)`, needs `const_eval = True` in the rule. So does a constant of type `Duration`: keep a number and convert it where it is used (C).

## Contracts (`rattle/docs/GUIDE.md`, `skills/rattle/SKILL.md`) C (`engine/tokenizer`, `engine/gguf`, `engine/files`), but D for `#[total]`, `prove!` and IO claims
```rattle
#[total]
pub fn max(x: u8, y: u8) -> u8
    requires { P }                       // callers prove it, nothing checks it at run time
    ensures name { result ≡ specs.larger x y }
{ if x < y { y } else { x } }
```
| In code | In a clause |
|---|---|
| `x: &T`, `x: &mut T` | `x.now`; `x.old` and `x.new` |
| `u8`..`usize`, `i32` | `ℕ` (where `-` stops at 0), `ℤ` with `<ℤ`, `+ℤ` |
| `Vec<T>`, `[T; N]`, `&[T]` | a list: `length xs.now`, `get_elem? xs.now i ≡ Some v` |
| constant `K` | `types.K`. A bare `Some K ↦` in a pattern matches anything |

`#[never_panics]`, `#[total]` (no IO allowed), `#[partial]`, `#[unconfined]` (needed by `println!`, and then `main`
can promise nothing). `prove! { .. };` states a fact inside a body. Type invariants are `ghost name: { .. }` fields.
IO claims use `requires io`, `always io`, `ensures io` (`rattle/tests/programs/cat/src/main.rt`).

## Proof files C (`tests/rattle_smoke/proofs`, measures in `engine/gguf/proofs/Invariants.antt`)
```antt
from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where          -- `mod invariants` in Invariants.antt
pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
```
`for &x in items` has the field `loop-x`, and `now.x-iterator` is the list of what is left. No measure is needed
(`rattle/docs/REFERENCE.md`, "count_above"). A finished one, for `largest_from` in our `specs/Lib.antt`:
```antt
from Rattle.rattle_smoke.crate.given use largest-given
abbrev pub largest {𝓁} : largest-given {𝓁, _}
largest = record {
  loop-x = λ now. largest_from now.most now.x-iterator ≡ largest_from 0 now.items.now;
}
```
Loop `while i < n` has the fields `loop-i` (invariant) and `loop-i-measure` (total code only). A label renames it:
`'scan: while`. A loop keeps only what its invariant says. Copy goal names from the output and never guess them.
The full import block to paste is in `skills/rattle/SKILL.md`, "A whole crate". Lemma lists are in
`skills/rattle/references/lemmas.md`.

## AnTT (`skills/antt/SKILL.md`)
Compiled here: `tests/antt_smoke` has an `omega` proof with hypotheses, one with `/` and `%`, a tuple of goals and an
induction over lists with its recursive call given to `omega`. The checker is
`/mnt/Stuff/rattle/rattle/build/cargo/x86_64-unknown-linux-musl/release/antt`. C
- Tactics are terms: `omega` (linear arithmetic), `grind`, `grind_qf`, `simp (a, b)`, `rw (a, ← b) t`, `cc`.
- Definitions are shut: add the line `unfolding f` under the signature, or declare `abbrev`.
- Spaces matter: `a + b`, `[ 1, 2 ]`. Write `suc n`, not `n + 1`, in an index. `→` and `λ x. e`.
- `?name` is a hole. `_` is not.
- Exit 3 (a limit) says nothing against the text.

## SIMD (`rattle/library/core/src/simd`) D, and C for `from_slice`, `splat`, `to_array`, `cast`, `mul_add`, `reduce_sum`, `swizzle_dyn`, `load_or` and `simd_eq`
`use core::simd::prelude::*;` gives `Simd<T, N>` with N a power of two up to 64, such as `u8x16`.
`from_slice`, `splat`, `to_array`, `swizzle`, `swizzle_dyn`, `simd_eq`, `to_bitmask`, `cast`, `mul_add`,
`reduce_sum`, `sqrt`, `exp`, `ln`, `load_or`, `gather_or`. Integer lanes wrap and float lanes may be NaN, with no goals.
- **Slow:** casts from or to floats, integer division, and swizzles with non-literal indices go one lane at a time
  (`skills/rattle/references/large.md`, step 9). Dequantizing needs int-to-float casts, so time this first.
- **Measured here (C, `bench/simd_speed`, one P core, data in L1, unproved O3 build):** `i32x8.cast::<f32>()` 1.1 billion
  numbers/s. Adding 0x4b400000 to the integer's bits, transmuting and subtracting 12582912.0 gives the same bits for
  |x| < 2^22, at 38 billion/s. FP32 dot 43 billion weights/s, a Q4_K-shaped 4-bit dot 25 billion weights/s. Never use the cast in a hot loop.
- **Shifts of byte vectors (`u8x16`) can go one byte at a time** (2026-12-22): always when the size isn't a literal, and `<< 4` or `<< 2`
  before a mask did too, which made a 6-bit product 2 to 2.5 times slower. `>> u8x16::splat(4)` is fast, and `swizzle_dyn` with a table
  does the rest. C
- There is no safe cast between a float vector and its bits. Use `convert.rt` in `engine/kernels`, which wraps
  `core::operations::transmute` and is proved by hand in `proofs/Casts.antt`. C
- A horizontal `reduce_sum` at the end can make the optimizer split whole loops into lanes, which halved the speed of a
  Q4_K product. Look at `objdump` when a kernel is slow. C
- There is no `f16` or `bf16` type in `library/core/src`.

## `asm fn` (`rattle/logic/assembly/README.md`) D
```rattle
#[total]
asm fn name(to: &mut [u32], from: &[u32]) requires { .. } ensures { .. }
    for "x86-64-v3" { specs.in_avx2 }
{ /* reference body in Rattle */ }
```
- The instruction list has AVX2, FMA (`vfmadd231ps`), `vpmaddubsw`, `vpmaddwd`, `vpshufb`, `vcvtdq2ps`.
- **No AVX-VNNI and no F16C.** `vpdpbusd` is only in the AVX-512 notation, and `vcvtph2ps` is nowhere.
- The reference body has to be proved, and then the code has to be proved equal to it. An unproved build runs the
  reference body, so a speed test needs a proved one.
- **No verdict covers a program that has both foreign code and an `asm fn`**
  (`rattle/compiler/backend/abi/ffi/README.md`, line 172). Such a binary has to be `proved = False`, and an unproved
  build runs the reference body. So `asm fn` kernels can't run in a binary that links CUDA.

## Threads and atomics C (`engine/cards`, `engine/math`), but D for `Leveled`
`std::thread::join(|| .., || ..)` over disjoint slices is the cheapest to prove. `thread::spawn(f).join()`,
`Mutex<T>` (may deadlock) and `Mutex<T, Leveled>` (proved not to). `Relaxed` acts like acquire or release.
Example: `rattle/tests/programs/counter/src/main.rt`.

## System calls (`rattle/library/std/src/os/linux.rt`) D, and C for `pread64`, `fadvise64` (`engine/files`) and sockets
Wrapped: `openat`, `pread64`, `fstat`, `fadvise64`, `readahead`, `clock_gettime`, `sched_getaffinity`, sockets, `epoll_*`.
**Refused on purpose** (`rattle/logic/linux/calls/src/Calls.antt`, `left_out`): `mmap`, `munmap`, `madvise`, `mlock`,
`mprotect`, `clone`, `futex`, `sched_setaffinity`, `setrlimit`, `seccomp`, `kill`. The runtime makes some of these itself.
The heap asks for huge pages for blocks that fill a 2 MiB segment (`rattle/library/heap/README.md`).

## C and CUDA (`rattle/compiler/backend/abi/ffi/README.md`) C (`tests/ffi_smoke`, `engine/gpu`)
```rattle
unsafe extern "C" {
    #[link_name = "htons"]
    safe fn swap_bytes(value: u16) -> u16 ensures { .. };   // the contract is an axiom
}
```
- A slice parameter is two C arguments, the address and the length. Structs need `#[repr(C)]`. Use `bool` or
  `repr(u32)`, not small enums.
- Rule: `rattle_binary(name = "app", axioms = ["app::ffi::*"], cc_deps = ["//shim"])`. An empty `cc_deps` still links libc.
- libc then starts the process and threads are pthreads. The verdict covers MIR only. Foreign code has 100 KiB of
  stack by default (`foreign_stack`), which CUDA may exceed.
- Give buffers as `&mut`. An import that takes a raw pointer and has no starred clause claims to touch nothing there.

## Proof habits C (`engine/`)
- A function in a submodule is named `read-skip_value`, a method `values-impl-Gguf-words`, a loop's field
  `loop-VARIABLE`, or its label. In a macro the variable is `i!`. The trial prints each name.
- Generic functions, and those that do IO, take an argument: `abbrev pub f {𝓁} : (g : _) → f-given {𝓁, _} g` and
  `f _ = record { .. }`.
- `for &x in items` leaves the rest of the list in `now.x-iterator`. Lemmas about `xs ++ [ x ]` in `default_tactic` close pushes.
- Compare with a division or a subtraction (`bytes.len() / size != count`), not with a product, or the goal asks whether
  the product overflows.
- A `Condvar` wait needs the invariant `now.state.debt.is_owed ≡ false`.
- A trait's method can't be marked `#[partial]`. Mark each impl's.
- A file beside `proofs/Lib.antt` needs a `mod Name` line in its header. Core's own proof modules can't be imported.
- Two crates in one build can't share a name.

## Errors
`skills/rattle/references/errors.md` is indexed by message. Most common: a missing import in an AnTT file, a loop
with a weak invariant, a plain `pub` spec that should be `abbrev pub`, and `xs.len()` written inside a clause.

Seen here (C):
- "`fits` has goals that its tactic doesn't prove", with a goal named `fits-overflow_sub-after_base-goal`: the
  subtraction may go below 0. Add the missing check.
- The same message for `largest`, about `loop-x`: the code no longer keeps the invariant.
- "No repository visible as '@rules_rust'": our module can't import Rattle's `.bazelrc`. Name the flag
  `--@@rules_rust+//rust/toolchain/channel=nightly`, as our `.bazelrc` does.

## Samples built here, for copying from
`tests/programs/cat` (IO contracts), `tests/programs/counter` (threads) and `examples/ray_tracer/lanes` (`Simd`) build with
proofs. `tests/ffi/libc` and `tests/ffi/arguments` (C calls) pass their tests but are `proved = False`. A proved
binary with a foreign axiom builds and runs (`tests/ffi_smoke`), and a C `cc_library` works as its `cc_deps`. All are under `rattle/`. What is marked D above is still only copied from the docs.
