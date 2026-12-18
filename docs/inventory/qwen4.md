# GGUF inventory

## Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
version 3, 70 keys, 911 tensors, alignment 32, data at 11006560, file 23664328800

- `general.architecture` = qwen4exp
- `general.type` = model
- `general.sampling.top_k` = 20
- `general.sampling.top_p` = 0.949999988079071
- `general.sampling.temp` = 1.0
- `general.name` = Qwen4-35B-A3B
- `general.size_label` = 256x23B
- `general.license` = apache-2.0
- `general.quantized_by` = Unsloth
- `general.repo_url` = https://huggingface.co/unsloth
- `general.tags` = [1] ['unsloth']
- `qwen4exp.block_count` = 41
- `qwen4exp.context_length` = 1048576
- `qwen4exp.embedding_length` = 2048
- `qwen4exp.attention.head_count` = 16
- `qwen4exp.attention.head_count_kv` = 2
- `qwen4exp.rope.dimension_sections` = [4] [11, 11, 10, 0]
- `qwen4exp.rope.freq_base` = 10000000.0
- `qwen4exp.attention.layer_norm_rms_epsilon` = 9.999999974752427e-07
- `qwen4exp.expert_count` = 256
- `qwen4exp.expert_used_count` = 8
- `qwen4exp.attention.key_length` = 256
- `qwen4exp.attention.value_length` = 256
- `qwen4exp.expert_feed_forward_length` = 512
- `qwen4exp.expert_shared_feed_forward_length` = 512
- `qwen4exp.nextn_predict_layers` = 1
- `qwen4exp.ssm.conv_kernel` = 4
- `qwen4exp.ssm.state_size` = 128
- `qwen4exp.ssm.group_count` = 16
- `qwen4exp.ssm.time_step_rank` = 32
- `qwen4exp.ssm.inner_size` = 4096
- `qwen4exp.attention.recurrent_layers` = [41] [True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, True, True, True, False, False]
- `qwen4exp.full_attention_interval` = 4
- `qwen4exp.rope.dimension_count` = 64
- `qwen4exp.hyper_connection.count` = 4
- `qwen4exp.hyper_connection.low_rank` = 256
- `qwen4exp.attention.indexer.head_count` = 4
- `qwen4exp.attention.indexer.key_length` = 128
- `qwen4exp.attention.indexer.top_k` = 2048
- `qwen4exp.attention.compress_ratios` = [41] [0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 4]
- `qwen4exp.ple.layers` = [1] [1]
- `qwen4exp.ple.ngram_size` = 3
- `qwen4exp.ple.heads_per_ngram` = 8
- `qwen4exp.ple.conv_kernel` = 4
- `qwen4exp.ple.eos_token_id` = 248044
- `qwen4exp.ple.image_token_id` = 248056
- `qwen4exp.embedding_length_per_layer_input` = 128
- `qwen4exp.ple.layer_multipliers` = [3] [23703573157769, 20109073645365, 8052911324071]
- `qwen4exp.ple.head_offsets` = [16] [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
- `qwen4exp.ple.head_vocab_sizes` = [16] [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
- `tokenizer.ggml.model` = gpt2
- `tokenizer.ggml.pre` = qwen4
- `tokenizer.ggml.tokens` = [248320] ['!', '"', '#', '$', '%', '&', "'", '('] ...
- `tokenizer.ggml.token_type` = [248320] [1, 1, 1, 1, 1, 1, 1, 1] ...
- `tokenizer.ggml.merges` = [247587] ['Ġ Ġ', 'ĠĠ ĠĠ', 'i n', 'Ġ t', 'ĠĠĠĠ ĠĠĠĠ', 'e r', 'ĠĠ Ġ', 'o n'] ...
- `tokenizer.ggml.eos_token_id` = 248046
- `tokenizer.ggml.padding_token_id` = 248044
- `tokenizer.ggml.add_bos_token` = False
- `tokenizer.ggml.add_eos_token` = False
- `tokenizer.chat_template` = '{#- Qwen4 Jinja chat template for compatibility only. Deliberate omissions:\n    - tool-result ordering is limited to text-only runs with explicit tool_call_id.\n      Media runs keep input order: HF collects media before rendering this template.\n      Missing/null tool_call_id never falls back to id: newer HF versions strip null\n      fields before rendering, so these cases cannot be distinguished ' ... (11373 chars)
- `tokenizer.ggml.clean_spaces` = False
- `general.quantization_version` = 2
- `general.file_type` = 15
- `quantize.imatrix.file` = Qwen4-35B-A3B-GGUF/imatrix_unsloth.gguf
- `quantize.imatrix.dataset` = unsloth_calibration_Qwen4-35B-A3B.txt
- `quantize.imatrix.entries_count` = 632
- `quantize.imatrix.chunks_count` = 93
- `split.no` = 0
- `split.tensors.count` = 912
- `split.count` = 2

## Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
version 3, 3 keys, 1 tensors, alignment 32, data at 192, file 11520258240

- `split.no` = 1
- `split.count` = 2
- `split.tensors.count` = 912

## Tensor groups

| name | shape (ne) | type id | bits/elem | count | MiB | blocks |
|---|---|---|---|---|---|---|
| blk.N.ffn_gate_inp.weight | 2048x256 | 0 | 32.000 | 41 | 82.00 | 0-40 |
| blk.N.ffn_gate_inp_shexp.weight | 2048 | 0 | 32.000 | 41 | 0.32 | 0-40 |
| blk.N.hc_attn_down_inject.weight | 8192x260 | 8 | 8.500 | 40 | 86.33 | 0-39 |
| blk.N.hc_attn_norm.weight | 8192 | 0 | 32.000 | 41 | 1.28 | 0-40 |
| blk.N.hc_ffn_down_inject.weight | 8192x260 | 8 | 8.500 | 40 | 86.33 | 0-39 |
| blk.N.hc_ffn_norm.weight | 8192 | 0 | 32.000 | 41 | 1.28 | 0-40 |
| blk.N.ssm_a | 32 | 0 | 32.000 | 30 | 0.00 | 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 |
| blk.N.ssm_beta_alpha.weight | 2048x64 | 8 | 8.500 | 30 | 3.98 | 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 |
| blk.N.ssm_conv1d.weight | 4x8192 | 0 | 32.000 | 30 | 3.75 | 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 |
| blk.N.ssm_dt.bias | 32 | 0 | 32.000 | 30 | 0.00 | 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 |
| blk.N.ssm_norm.weight | 128 | 0 | 32.000 | 30 | 0.01 | 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 |
| blk.N.ple_conv1d.weight | 4x8192 | 1 | 16.000 | 1 | 0.06 | 1 |
| blk.N.ple_key.weight | 2048x8192 | 30 | 16.000 | 1 | 32.00 | 1 |
| blk.N.ple_norm_conv.weight | 8192 | 0 | 32.000 | 1 | 0.03 | 1 |
| blk.N.ple_norm_key.weight | 8192 | 0 | 32.000 | 1 | 0.03 | 1 |
| blk.N.ple_norm_query.weight | 8192 | 0 | 32.000 | 1 | 0.03 | 1 |
| blk.N.ple_value.weight | 2048x2048 | 30 | 16.000 | 1 | 8.00 | 1 |
| blk.N.attn_k_norm.weight | 256 | 0 | 32.000 | 11 | 0.01 | 3,7,11,15,19,23,27,31,35,39-40 |
| blk.N.attn_q_norm.weight | 256 | 0 | 32.000 | 11 | 0.01 | 3,7,11,15,19,23,27,31,35,39-40 |
| blk.N.indexer.k_norm.weight | 128 | 0 | 32.000 | 11 | 0.01 | 3,7,11,15,19,23,27,31,35,39-40 |
| blk.N.indexer.k_proj.weight | 2048x128 | 30 | 16.000 | 11 | 5.50 | 3,7,11,15,19,23,27,31,35,39-40 |
| blk.N.indexer.q_norm.weight | 128 | 0 | 32.000 | 11 | 0.01 | 3,7,11,15,19,23,27,31,35,39-40 |
| blk.N.indexer.q_proj.weight | 2048x512 | 30 | 16.000 | 11 | 22.00 | 3,7,11,15,19,23,27,31,35,39-40 |
| output_hc_down.weight | 8192x256 | 8 | 8.500 | 1 | 2.12 |  |
| output_hc_norm.weight | 8192 | 0 | 32.000 | 1 | 0.03 |  |
| output_hc_up.weight | 256x8192 | 8 | 8.500 | 1 | 2.12 |  |
| blk.N.ffn_gate_exps.weight | 2048x512x256 | 23 | 4.250 | 8 | 1088.00 | 0-7 |
| blk.N.ffn_up_exps.weight | 2048x512x256 | 23 | 4.250 | 8 | 1088.00 | 0-7 |
| blk.N.ffn_gate_exps.weight | 2048x512x256 | 12 | 4.500 | 24 | 3456.00 | 8-31 |
| blk.N.ffn_up_exps.weight | 2048x512x256 | 12 | 4.500 | 24 | 3456.00 | 8-31 |
| blk.N.ffn_gate_exps.weight | 2048x512x256 | 13 | 5.500 | 9 | 1584.00 | 32-40 |
| blk.N.ffn_up_exps.weight | 2048x512x256 | 13 | 5.500 | 9 | 1584.00 | 32-40 |
| blk.N.ffn_down_exps.weight | 512x2048x256 | 13 | 5.500 | 33 | 5808.00 | 0-31,40 |
| blk.N.ffn_down_exps.weight | 512x2048x256 | 14 | 6.562 | 8 | 1680.00 | 32-39 |
| blk.N.ffn_down_shexp.weight | 512x2048 | 8 | 8.500 | 40 | 42.50 | 0-39 |
| blk.N.ffn_gate_shexp.weight | 2048x512 | 8 | 8.500 | 40 | 42.50 | 0-39 |
| blk.N.ffn_up_shexp.weight | 2048x512 | 8 | 8.500 | 40 | 42.50 | 0-39 |
| blk.N.attn_qkv_gate.weight | 2048x12288 | 8 | 8.500 | 30 | 765.00 | 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 |
| blk.N.ssm_out.weight | 4096x2048 | 8 | 8.500 | 30 | 255.00 | 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38 |
| blk.N.attn_k.weight | 2048x512 | 8 | 8.500 | 10 | 10.62 | 3,7,11,15,19,23,27,31,35,39 |
| blk.N.attn_output.weight | 4096x2048 | 8 | 8.500 | 10 | 85.00 | 3,7,11,15,19,23,27,31,35,39 |
| blk.N.attn_q.weight | 2048x8192 | 8 | 8.500 | 10 | 170.00 | 3,7,11,15,19,23,27,31,35,39 |
| blk.N.attn_v.weight | 2048x512 | 8 | 8.500 | 10 | 10.62 | 3,7,11,15,19,23,27,31,35,39 |
| blk.N.hc_attn_up.weight | 256x8192 | 8 | 8.500 | 40 | 85.00 | 0-39 |
| blk.N.hc_ffn_up.weight | 256x8192 | 8 | 8.500 | 40 | 85.00 | 0-39 |
| blk.N.attn_k.weight | 2048x512 | 13 | 5.500 | 1 | 0.69 | 40 |
| blk.N.attn_output.weight | 4096x2048 | 13 | 5.500 | 1 | 5.50 | 40 |
| blk.N.attn_q.weight | 2048x8192 | 13 | 5.500 | 1 | 11.00 | 40 |
| blk.N.attn_v.weight | 2048x512 | 13 | 5.500 | 1 | 0.69 | 40 |
| blk.N.ffn_down_shexp.weight | 512x2048 | 13 | 5.500 | 1 | 0.69 | 40 |
| blk.N.ffn_gate_shexp.weight | 2048x512 | 13 | 5.500 | 1 | 0.69 | 40 |
| blk.N.ffn_up_shexp.weight | 2048x512 | 13 | 5.500 | 1 | 0.69 | 40 |
| blk.N.hc_attn_down_inject.weight | 8192x260 | 13 | 5.500 | 1 | 1.40 | 40 |
| blk.N.hc_attn_up.weight | 256x8192 | 13 | 5.500 | 1 | 1.38 | 40 |
| blk.N.hc_ffn_down_inject.weight | 8192x260 | 13 | 5.500 | 1 | 1.40 | 40 |
| blk.N.hc_ffn_up.weight | 256x8192 | 13 | 5.500 | 1 | 1.38 | 40 |
| blk.N.nextn.eh_proj.weight | 4096x2048 | 13 | 5.500 | 1 | 5.50 | 40 |
| blk.N.nextn.enorm.weight | 2048 | 0 | 32.000 | 1 | 0.01 | 40 |
| blk.N.nextn.hc_head_down.weight | 8192x256 | 13 | 5.500 | 1 | 1.38 | 40 |
| blk.N.nextn.hc_head_norm.weight | 8192 | 0 | 32.000 | 1 | 0.03 | 40 |
| blk.N.nextn.hc_head_up.weight | 256x8192 | 13 | 5.500 | 1 | 1.38 | 40 |
| blk.N.nextn.hnorm.weight | 8192 | 0 | 32.000 | 1 | 0.03 | 40 |
| output.weight | 2048x248320 | 8 | 8.500 | 1 | 515.31 |  |
| token_embd.weight | 2048x248320 | 13 | 5.500 | 1 | 333.44 |  |
| per_layer_token_embd.weight | 128x160003584 | 20 | 4.500 | 1 | 10986.57 |  |
