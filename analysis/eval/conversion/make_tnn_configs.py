# Run inside a copy of the course Megatron-Bridge-utils (here: teams/tnn/analysis/mbu).
# Creates HF config + Bridge run_config + tokenizer dirs for TNN scaling models
# (Qwen3-style, tied embeddings: the scaling checkpoints contain no output_layer.weight).
import json, re, shutil, os
SIZES = {'100m': (18, 512, 2048, 8, 4), '200m': (20, 768, 2304, 12, 6), '400m': (26, 1024, 2560, 16, 8), '800m': (32, 1280, 4096, 16, 8)}
TOK = '/cluster/work/projects/nn12345k/<user>/tokenizers/nob_eng_bpe_32k'
base = json.load(open('configs/bokmaal-0.6B/config.json'))
tpl = open('templates/bokmaal-0.6B/run_config.yaml').read()
if not os.path.exists('tokenizers/nob_eng_bpe_32k'): shutil.copytree(TOK, 'tokenizers/nob_eng_bpe_32k')
for s, (L, H, F, A, G) in SIZES.items():
    name = f'tnn-{s}'
    c = dict(base); c.update(num_hidden_layers=L, hidden_size=H, intermediate_size=F, num_attention_heads=A, num_key_value_heads=G, head_dim=128, tie_word_embeddings=True, layer_types=['full_attention'] * L, max_window_layers=L)
    os.makedirs(f'configs/{name}', exist_ok=True); json.dump(c, open(f'configs/{name}/config.json', 'w'), indent=2)
    t = tpl
    for k, v in dict(num_layers=L, hidden_size=H, ffn_hidden_size=F, num_attention_heads=A, num_query_groups=G).items():
        t, n = re.subn(rf'(\n\s+{k}: )\S+', rf'\g<1>{v}', t); assert n >= 1, k
    t = re.sub(r'(\n\s+share_embeddings_and_output_weights: )\S+', r'\g<1>true', t)
    t = t.replace('tokenizers/bokmaal-0.6B', 'tokenizers/nob_eng_bpe_32k')
    os.makedirs(f'templates/{name}', exist_ok=True); open(f'templates/{name}/run_config.yaml', 'w').write(t)
    if not os.path.exists(f'tokenizers/{name}'): shutil.copytree(TOK, f'tokenizers/{name}')
    print(name, 'ok')
