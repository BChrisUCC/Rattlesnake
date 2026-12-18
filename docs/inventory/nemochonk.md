# GGUF inventory

## NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
version 3, 67 keys, 952 tensors, alignment 32, data at 19264416, file 49524185280

- `general.architecture` = nemochonk
- `general.type` = model
- `general.name` = NemoChonk-Nano-95B-A7B-Preview
- `general.size_label` = 95B-A7B
- `general.license` = other
- `general.license.name` = mistral-5-ecosystem-open-weight-license
- `general.license.link` = https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md
- `general.tags` = [1] ['unsloth']
- `general.languages` = [49] ['en', 'fr', 'de', 'es', 'pt', 'it', 'ja', 'ko', 'ru', 'zh', 'ar', 'fa', 'id', 'ms', 'ne', 'pl', 'ro', 'sr', 'sv', 'tr', 'uk', 'vi', 'hi', 'bn', 'bg', 'hr', 'cs', 'da', 'nl', 'et', 'fi', 'el', 'hu', 'ga', 'lv', 'lt', 'mt', 'sk', 'sl', 'th', 'he', 'ta', 'te', 'kn', 'ml', 'mr', 'gu', 'ur', 'or']
- `nemochonk.block_count` = 40
- `nemochonk.context_length` = 1048576
- `nemochonk.embedding_length` = 3072
- `nemochonk.feed_forward_length` = [40] [12288, 12288, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12288, 12288]
- `nemochonk.attention.head_count` = 16
- `nemochonk.attention.head_count_kv` = [40] [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
- `nemochonk.rope.freq_base` = 10000.0
- `nemochonk.attention.layer_norm_rms_epsilon` = 9.999999747378752e-06
- `nemochonk.attention.key_length` = 256
- `nemochonk.attention.value_length` = 256
- `nemochonk.expert_count` = 512
- `nemochonk.expert_used_count` = 10
- `nemochonk.expert_shared_count` = 1
- `nemochonk.expert_feed_forward_length` = [40] [0, 0, 0, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 0, 4096, 4096, 0, 0]
- `nemochonk.expert_weights_scale` = 3.1600000858306885
- `nemochonk.expert_weights_norm` = True
- `nemochonk.expert_gating_func` = 2
- `nemochonk.moe_latent_size` = 768
- `nemochonk.attention.indexer.head_count` = 4
- `nemochonk.attention.indexer.key_length` = 128
- `nemochonk.attention.indexer.top_k` = 2048
- `nemochonk.attention.layer_norm_epsilon` = 9.999999974752427e-07
- `nemochonk.ssm.conv_kernel` = 4
- `nemochonk.ssm.group_count` = 24
- `nemochonk.ssm.state_size` = 128
- `nemochonk.ssm.time_step_rank` = 24
- `nemochonk.ssm.inner_size` = 1536
- `nemochonk.router_bias_space` = score
- `nemochonk.hyper_connection.count` = 3
- `tokenizer.ggml.model` = gpt2
- `tokenizer.ggml.pre` = tekken-num3
- `tokenizer.ggml.merges` = [532391] ['Ġ Ġ', 'Ġ ĠĠĠ', 'ĠĠ ĠĠ', 'ĠĠĠ Ġ', 'e r', 'e n', 'i n', 'Ġ d'] ...
- `tokenizer.ggml.bos_token_id` = 1
- `tokenizer.ggml.eos_token_id` = 2
- `tokenizer.ggml.unknown_token_id` = 0
- `tokenizer.ggml.padding_token_id` = 11
- `tokenizer.ggml.tokens` = [262144] ['<unk>', '<s>', '</s>', '[INST]', '[/INST]', '[AVAILABLE_TOOLS]', '[/AVAILABLE_TOOLS]', '[TOOL_RESULTS]'] ...
- `tokenizer.ggml.scores` = [262144] [0, 0, 0, 0, 0, 0, 0, 0] ...
- `tokenizer.ggml.token_type` = [262144] [3, 3, 3, 3, 3, 3, 3, 3] ...
- `nemochonk.vocab_size` = 262144
- `tokenizer.ggml.add_bos_token` = True
- `tokenizer.ggml.add_eos_token` = False
- `general.quantization_version` = 2
- `general.file_type` = 38
- `split.no` = 0
- `split.tensors.count` = 1048
- `split.count` = 2
- `tokenizer.chat_template` = "{#- Mirrors mistral_common (tokenizer v15) InstructTokenizerV15 + InstructRequestNormalizerV15 -#}\n{%- macro content(message, state, strip=false) -%}\n    {%- set state.sep = '\\n\\n' if state.text else '' -%}\n    {%- if message.content is string and message.content -%}\n        {%- set c = message.content -%}\n        {%- if message.role in ['user', 'tool'] and '<__media_' in c -%}\n            {#- ups" ... (10060 chars)
- `general.basename` = NemoChonk-Nano
- `general.quantized_by` = Unsloth
- `general.repo_url` = https://huggingface.co/unsloth
- `general.base_model.count` = 1
- `general.base_model.0.name` = NemoChonk Nano 95B A7B Preview
- `general.base_model.0.organization` = Mistralai
- `general.base_model.0.repo_url` = https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
- `general.sampling.temp` = 1.0
- `general.sampling.top_p` = 1.0
- `general.sampling.min_p` = 0.004999999888241291

## NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf
version 3, 3 keys, 96 tensors, alignment 32, data at 7808, file 3858659584

- `split.no` = 1
- `split.tensors.count` = 1048
- `split.count` = 2

## Tensor groups

| name | shape (ne) | type id | bits/elem | count | MiB | blocks |
|---|---|---|---|---|---|---|
| hc_head_read.weight | 3x1x1x1 | 0 | 85.333 | 1 | 0.00 |  |
| output.weight | 3072x262144x1x1 | 8 | 8.500 | 1 | 816.00 |  |
| output_norm.weight | 3072x1x1x1 | 0 | 32.000 | 1 | 0.01 |  |
| token_embd.weight | 3072x262144x1x1 | 8 | 8.500 | 1 | 816.00 |  |
| blk.N.attn_gate.weight | 3072x1536x1x1 | 8 | 8.500 | 32 | 153.00 | 0-2,4-6,8-11,13-16,18-21,23-26,28-31,33-35,37-39 |
| blk.N.attn_k.weight | 3072x9216x1x1 | 8 | 8.500 | 32 | 918.00 | 0-2,4-6,8-11,13-16,18-21,23-26,28-31,33-35,37-39 |
| blk.N.attn_norm.weight | 3072x1x1x1 | 0 | 32.000 | 40 | 0.47 | 0-39 |
| blk.N.attn_output.weight | 1536x3072x1x1 | 8 | 8.500 | 32 | 153.00 | 0-2,4-6,8-11,13-16,18-21,23-26,28-31,33-35,37-39 |
| blk.N.attn_q.weight | 3072x3072x1x1 | 8 | 8.500 | 32 | 306.00 | 0-2,4-6,8-11,13-16,18-21,23-26,28-31,33-35,37-39 |
| blk.N.attn_v.weight | 3072x4608x1x1 | 8 | 8.500 | 32 | 459.00 | 0-2,4-6,8-11,13-16,18-21,23-26,28-31,33-35,37-39 |
| blk.N.ffn_down.weight | 12288x3072x1x1 | 8 | 8.500 | 4 | 153.00 | 0-1,38-39 |
| blk.N.ffn_norm.weight | 3072x1x1x1 | 0 | 32.000 | 32 | 0.38 | 0-1,3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-39 |
| blk.N.ffn_up.weight | 3072x12288x1x1 | 8 | 8.500 | 4 | 153.00 | 0-1,38-39 |
| blk.N.hc_attn_mix.weight | 3x3x1x1 | 0 | 56.889 | 40 | 0.00 | 0-39 |
| blk.N.hc_attn_read.weight | 3x1x1x1 | 0 | 85.333 | 40 | 0.00 | 0-39 |
| blk.N.hc_attn_write.weight | 3x1x1x1 | 0 | 85.333 | 40 | 0.00 | 0-39 |
| blk.N.hc_ffn_mix.weight | 3x3x1x1 | 0 | 56.889 | 32 | 0.00 | 0-1,3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-39 |
| blk.N.hc_ffn_read.weight | 3x1x1x1 | 0 | 85.333 | 32 | 0.00 | 0-1,3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-39 |
| blk.N.hc_ffn_write.weight | 3x1x1x1 | 0 | 85.333 | 32 | 0.00 | 0-1,3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-39 |
| blk.N.ssm_a.weight | 24x1x1x1 | 0 | 32.000 | 32 | 0.00 | 0-2,4-6,8-11,13-16,18-21,23-26,28-31,33-35,37-39 |
| blk.N.ssm_alpha.weight | 3072x24x1x1 | 8 | 8.500 | 32 | 2.39 | 0-2,4-6,8-11,13-16,18-21,23-26,28-31,33-35,37-39 |
| blk.N.ssm_beta.weight | 3072x72x1x1 | 8 | 8.500 | 32 | 7.17 | 0-2,4-6,8-11,13-16,18-21,23-26,28-31,33-35,37-39 |
| blk.N.ssm_conv1d.weight | 4x16896x1x1 | 0 | 32.000 | 32 | 8.25 | 0-2,4-6,8-11,13-16,18-21,23-26,28-31,33-35,37-39 |
| blk.N.ssm_dt.bias | 24x1x1x1 | 0 | 32.000 | 32 | 0.00 | 0-2,4-6,8-11,13-16,18-21,23-26,28-31,33-35,37-39 |
| blk.N.ssm_norm.weight | 1536x1x1x1 | 0 | 32.000 | 32 | 0.19 | 0-2,4-6,8-11,13-16,18-21,23-26,28-31,33-35,37-39 |
| blk.N.attn_k.weight | 3072x256x1x1 | 8 | 8.500 | 8 | 6.38 | 3,7,12,17,22,27,32,36 |
| blk.N.attn_output.weight | 4096x3072x1x1 | 8 | 8.500 | 8 | 102.00 | 3,7,12,17,22,27,32,36 |
| blk.N.attn_q.weight | 3072x4096x1x1 | 8 | 8.500 | 8 | 102.00 | 3,7,12,17,22,27,32,36 |
| blk.N.attn_v.weight | 3072x256x1x1 | 8 | 8.500 | 8 | 6.38 | 3,7,12,17,22,27,32,36 |
| blk.N.exp_probs_b.bias | 512x1x1x1 | 0 | 32.000 | 28 | 0.05 | 3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-37 |
| blk.N.ffn_down_exps.weight | 4096x768x512x1 | 39 | 4.250 | 28 | 22848.00 | 3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-37 |
| blk.N.ffn_down_shexp.weight | 4096x3072x1x1 | 8 | 8.500 | 28 | 357.00 | 3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-37 |
| blk.N.ffn_gate_inp.weight | 3072x512x1x1 | 0 | 32.000 | 28 | 168.00 | 3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-37 |
| blk.N.ffn_latent_down.weight | 3072x768x1x1 | 8 | 8.500 | 28 | 66.94 | 3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-37 |
| blk.N.ffn_latent_up.weight | 768x3072x1x1 | 8 | 8.500 | 28 | 66.94 | 3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-37 |
| blk.N.ffn_pre_exp_norm.weight | 3072x1x1x1 | 0 | 32.000 | 28 | 0.33 | 3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-37 |
| blk.N.ffn_routed_norm.weight | 768x1x1x1 | 0 | 32.000 | 28 | 0.08 | 3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-37 |
| blk.N.ffn_up_exps.weight | 768x4096x512x1 | 39 | 4.250 | 28 | 22848.00 | 3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-37 |
| blk.N.ffn_up_shexp.weight | 3072x4096x1x1 | 8 | 8.500 | 28 | 357.00 | 3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-37 |
| blk.N.hc_moe_read.weight | 3x1x1x1 | 0 | 85.333 | 28 | 0.00 | 3-5,7-10,12-15,17-20,22-25,27-30,32-34,36-37 |
| blk.N.indexer.attn_k.weight | 3072x128x1x1 | 8 | 8.500 | 8 | 3.19 | 3,7,12,17,22,27,32,36 |
| blk.N.indexer.attn_q_b.weight | 3072x512x1x1 | 8 | 8.500 | 8 | 12.75 | 3,7,12,17,22,27,32,36 |
| blk.N.indexer.k_norm.bias | 128x1x1x1 | 0 | 32.000 | 8 | 0.00 | 3,7,12,17,22,27,32,36 |
| blk.N.indexer.k_norm.weight | 128x1x1x1 | 0 | 32.000 | 8 | 0.00 | 3,7,12,17,22,27,32,36 |
| blk.N.indexer.proj.weight | 3072x4x1x1 | 0 | 32.000 | 8 | 0.38 | 3,7,12,17,22,27,32,36 |
| blk.N.indexer.q_norm.bias | 3072x1x1x1 | 0 | 32.000 | 8 | 0.09 | 3,7,12,17,22,27,32,36 |
| blk.N.indexer.q_norm.weight | 3072x1x1x1 | 0 | 32.000 | 8 | 0.09 | 3,7,12,17,22,27,32,36 |
