# Build the cooldown Slurm script from the team's proven train_7b.slurm (only minimal changes).
import os, re
src = open("/cluster/projects/nn12345k/teams/tnn/train_7b.slurm").read()
s = src
def sub(pat, rep, count=1, flags=0):
    global s
    s, n = re.subn(pat, rep, s, count=count, flags=flags)
    assert n == count, f"pattern not found: {pat}"
sub(r"#SBATCH --job-name=\S+", "#SBATCH --job-name=tnn7b-cd")
sub(r"\nOUTPUT_DIR=\S+", "\nOUTPUT_DIR=${CD_OUTPUT_DIR:?set CD_OUTPUT_DIR}")
sub(r'\nDATA_PATH="\\\n.*?_text_document"', "\nDATA_PATH=\"$(tr '\\\\n' ' ' < ${CD_BLEND:?set CD_BLEND})\"", flags=re.S)
sub(r"\nTRAIN_TOKENS=\S+", "\nTRAIN_TOKENS=${CD_TRAIN_TOKENS:?set CD_TRAIN_TOKENS}")
sub(r"\nCOOLDOWN_FRACTION=\S+", "\nCOOLDOWN_FRACTION=${CD_FRACTION:?set CD_FRACTION}")
sub(r"\nSAVE_INTERVAL=\S+", "\nSAVE_INTERVAL=${CD_SAVE_INTERVAL:-382}")
sub(r"--distributed-timeout-minutes 10", "--distributed-timeout-minutes 15")
sub(r'(--exit-duration-in-mins "\$EXIT_DURATION_MINS")', r'\1\n    --override-opt_param-scheduler\n    ${CD_EXIT_ITER:+--exit-interval $CD_EXIT_ITER}')
out = os.path.expanduser("~/prod/train_7b_cooldown.slurm")
h,b=s.split(chr(10),1)
open(out, "w").write(h+chr(10)+"# Cooldown version of teams/tnn/train_7b.slurm: own data mix, LR decay to 0, --override-opt_param-scheduler, 60-min timeout.\n" + b)
print("written", out)
