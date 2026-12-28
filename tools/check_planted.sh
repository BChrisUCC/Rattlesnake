#!/bin/bash
# Plants one bug in each of several copies of the engine's crates, and checks that the proofs refuse every copy.
set -euo pipefail
cd "$(dirname "$0")/.."
planted=tests/planted
trap 'rm -rf "$planted"' EXIT
rm -rf "$planted"; names=(); only=${1:-}   # with an argument, only the crate of that name
plant() { # NAME CRATE FILE OLD NEW
  if [ -n "$only" ] && [ "$only" != "$2" ]; then return; fi
  mkdir -p "$planted"; cp -r "engine/$2" "$planted/$1"
  python3 - "$planted/$1/src/$3" "$4" "$5" <<'P'
import sys
path, old, new = sys.argv[1:]; text = open(path).read()
assert text.count(old) == 1, f'expected exactly 1 match for: {old}'
open(path, 'w').write(text.replace(old, new, 1))
P
  names+=("$1:$2")
}
plant gguf_number_past_end   gguf    read.rt     'if bytes.len() - at < 8 {' 'if bytes.len() - at < 4 {'
plant gguf_text_past_end     gguf    read.rt     'if len > (bytes.len() - start) as u64 {' 'if len > bytes.len() as u64 {'
plant gguf_tensor_past_file  gguf    lib.rt      'if next > file_size || size > file_size - next {' 'if next > file_size {'
plant gguf_tensor_overlap    gguf    lib.rt      'start: next, size' 'start: data_start, size'
plant files_place_too_far    files   lib.rt      'done += count' 'done += count + 1'
plant memory_over_budget     memory  lib.rt      'if bytes > self.limit - self.used {' 'if bytes > self.limit {'
plant cpu_long_number        cpu     lib.rt      'if so_far >= MOST {' 'if false {'
plant kernels_block_past_end kernels blocks.rt   'eight(block, 16 + part * 32 + i * 8)' 'eight(block, 17 + part * 32 + i * 8)'
plant kernels_row_unchecked  kernels rows.rt     ' || bytes.len() / $size != out.len() / $len' ''
plant kernels_bad_transmute  kernels convert.rt  'bits: Simd<u32, N>) -> Simd<f32, N>' 'bits: Simd<u16, N>) -> Simd<f32, N>'
plant tokenizer_past_end     tokenizer split.rt    'return Some(((first - 0xc0) * 64 + a, at + 2));' 'return Some(((first - 0xc0) * 64 + a, at + 3));'
plant tokenizer_stands_still tokenizer split.rt    'Some((first, at + 1))' 'Some((first, at))'
plant json_past_end          json    lib.rt     'if bytes.len() - at < word.len() {' 'if bytes.len() < word.len() {'
plant json_escape_past_end   json    lib.rt     'if bytes.len() - at < 4 {' 'if bytes.len() - at < 3 {'
plant http_head_past_end     http    lib.rt     'if bytes.get(at + 1) == Some(&b'"'\\n'"') { Some(at) }' 'if bytes.get(at) != None { Some(at) }'
plant tokenizer_control_len  tokenizer vocabulary.rt ' && own.len() <= text.len()' ''
plant grammar_items_below_0  grammar   schema.rt  'while i > 0 {' 'while i < 9 {'
plant grammar_sub_overflow   grammar   lib.rt     'if let Some(nxt_sub) = cur.sub.checked_add(1) {' 'let nxt_sub = cur.sub + 1; if true {'
plant grammar_bad_bit_shift  grammar   lib.rt     'let bit = token & 63;' 'let bit = token;'
plant pictures_copy_past_end    pictures inflate.rt 'at > out.len() || count > out.len() - at' 'at > out.len() || count > out.len()'
plant pictures_wide_copy_room   pictures inflate.rt 'out.len() - at >= 272' 'out.len() - at >= 256'
plant pictures_place_past_block pictures scans.rt   '(ZIGZAG[at] & 63) as usize' 'ZIGZAG[at] as usize + 1'
plant pictures_place_unchecked  pictures scans.rt   'if at > 63 {' 'if at > 64 {'
plant pictures_wild_factor      pictures jpeg.rt    ' || across > 4 ||' ' ||'
plant pictures_endless_loop     pictures colour.rt  'while part >= of && of > 0 {' 'while part >= of {'
plant pictures_window_not_begun pictures resize.rt  'if window.start > y {' 'if window.start > y + 1 {'
plant pictures_too_many_pixels  pictures lib.rt     'Some(count) if count <= most_pixels && own' 'Some(count) if own'
plant pictures_text_of_padding  pictures base64.rt  'while padding < 2 && end > 0 &&' 'while padding < 2 &&'
plant template_find_past_end template  chars.rt   'if bytes.len() - at < what.len() {' 'if bytes.len() < what.len() {'
plant template_bad_count     template  numbers.rt 'if number > 0 { number as usize }' 'if number != 0 { number as usize }'
if [ "${#names[@]}" -eq 0 ]; then
  echo "FAILED: no planted bugs matched crate filter '${only}'" >&2
  exit 1
fi
targets=(); for name in "${names[@]}"; do targets+=("//$planted/$name"); done
ref/bin/bazel build --keep_going --jobs=${JOBS:-4} --distdir="$PWD/ref/distdir" --disk_cache="$HOME/.cache/rattle-disk" \
  --color=no --curses=no "${targets[@]}" > logs/planted.log 2>&1 || true
failed=0
for name in "${names[@]}"; do
  copy=${name%%:*}
  reason=$(grep -A1 -E '^error' logs/planted.log | grep -B1 "$planted/$copy/" | grep -m1 '^error' || true)
  if [ -e "bazel-bin/$planted/$copy/${name##*:}.theorem" ] || [ -z "$reason" ]; then echo "FAILED: $copy"; failed=1
  else echo "ok: $copy is refused: ${reason#error: }" | cut -c1-150; fi
done
exit $failed
