# Conversion config for the 7B production model (Megatron -> HF, Qwen3 layout).
import json, re, shutil, os
os.chdir("/cluster/projects/nn12345k/teams/tnn/analysis/mbu")
name, (L, H, F, A, G) = "tnn-7b", (40, 4096, 10240, 32, 8)
TOK = "/cluster/projects/nn12345k/teams/tnn/tokenizers/nob_nno_eng_bpe_96k_10b"
c = json.load(open("configs/tnn-m4-1b/config.json"))
c.update(num_hidden_layers=L, hidden_size=H, intermediate_size=F, num_attention_heads=A, num_key_value_heads=G,
         head_dim=128, tie_word_embeddings=True, vocab_size=96000, rope_theta=100000,
         layer_types=["full_attention"] * L, max_window_layers=L)
os.makedirs("configs/" + name, exist_ok=True)
json.dump(c, open("configs/%s/config.json" % name, "w"), indent=2)
t = open("templates/tnn-m4-1b/run_config.yaml").read()
for k, v in dict(num_layers=L, hidden_size=H, ffn_hidden_size=F, num_attention_heads=A, num_query_groups=G).items():
    t, n = re.subn(r"(\n\s+%s: )\S+" % k, r"\g<1>%s" % v, t); assert n >= 1, k
t, n = re.subn(r"(\n\s+rotary_base: )\S+", r"\g<1>100000", t)
print("rotary_base entries set:", n)
t = t.replace("tokenizers/tnn-m4-1b", "tokenizers/" + name)
assert "tokenizers/" + name in t
os.makedirs("templates/" + name, exist_ok=True)
open("templates/%s/run_config.yaml" % name, "w").write(t)
if not os.path.exists("tokenizers/" + name):
    shutil.copytree(TOK, "tokenizers/" + name)
print(name, "ok", sorted(os.listdir("tokenizers/" + name)))
