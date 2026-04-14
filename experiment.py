"""
Knowledge Distillation — Transferring a Teacher's Distribution to a Student
============================================================================
Trains DistilGPT-2 (6 layers, 82M params) on Tiny Shakespeare under two
objectives and compares them:

  A. Hard-label CE   : student minimises CE against ground-truth next tokens
  B. Soft-label KD   : student minimises KL(teacher_probs || student_probs)
                       weighted with temperature T — the Hinton et al. loss

KD loss (Hinton et al. 2015):
  L = (1-α) * CE(student, hard_labels)
    + α     * T² * KL(softmax(teacher/T) || softmax(student/T))

  T   = temperature (softer distribution reveals inter-class relationships)
  α   = distillation weight
  T²  = rescaling factor so KL and CE are on the same scale

Industry context:
  Distillation is the primary technique for model compression in production.
  Rather than training a small model from scratch, we teach it to match the
  output distribution of a larger, more capable model — capturing "dark
  knowledge" encoded in the teacher's soft probability assignments.

M4 design:
  - Both models on MPS (HuggingFace, no custom hooks)
  - Teacher frozen: forward only, no grad → fast
  - Batch 16, seq_len 32 → MPS sweet-spot
  - 150 steps per condition → ~3 min total
"""
import os, copy, time
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import GPT2LMHeadModel, GPT2Tokenizer, AutoModelForCausalLM

DEVICE   = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEED     = 42
torch.manual_seed(SEED); np.random.seed(SEED)
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

TRAIN_STEPS = 150
BATCH       = 16
SEQ_LEN     = 32
LR          = 3e-4
EVAL_STEPS  = 10    # checkpoint every N steps
EVAL_BATCH  = 32

# KD hyperparameters
TEMP        = 4.0   # temperature for softening distributions
ALPHA       = 0.7   # weight on KD loss (1-alpha on CE loss)

CORPUS_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "../../MinimalTransformer/data/shakespeare.txt"))

print("=" * 58)
print("Knowledge Distillation — GPT-2 Small → DistilGPT-2")
print("=" * 58)
print(f"\n  Teacher  : GPT-2 Small  (117M params, frozen)")
print(f"  Student  : DistilGPT-2  (82M params, fine-tuned)")
print(f"  Device   : {DEVICE}")
print(f"  Steps    : {TRAIN_STEPS}  batch={BATCH}  seq={SEQ_LEN}")
print(f"  KD temp  : T={TEMP}  α={ALPHA}")

# ── Data ──────────────────────────────────────────────────────────────────────
tokeniser = GPT2Tokenizer.from_pretrained("gpt2")
tokeniser.pad_token = tokeniser.eos_token

if os.path.exists(CORPUS_PATH):
    text = open(CORPUS_PATH).read()
else:
    # Fallback: use a small built-in corpus
    text = ("To be or not to be that is the question whether tis nobler in "
            "the mind to suffer the slings and arrows of outrageous fortune "
            "or to take arms against a sea of troubles ") * 500

tokens = tokeniser(text, return_tensors="pt")["input_ids"][0]
split  = int(0.9 * len(tokens))
train_ids, val_ids = tokens[:split], tokens[split:]

def get_batch(ids, batch=BATCH, seq=SEQ_LEN):
    ix = torch.randint(len(ids) - seq - 1, (batch,))
    x  = torch.stack([ids[i:i+seq]   for i in ix]).to(DEVICE)
    y  = torch.stack([ids[i+1:i+seq+1] for i in ix]).to(DEVICE)
    return x, y

def eval_ppl(model, ids, n=EVAL_BATCH):
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(8):
            x, y = get_batch(ids, batch=n)
            logits = model(x).logits
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            losses.append(loss.item())
    model.train()
    return float(np.exp(np.mean(losses)))

# ── Load models ───────────────────────────────────────────────────────────────
print("\nLoading teacher (GPT-2 Small) and student (DistilGPT-2)...")
teacher = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
teacher.eval()
for p in teacher.parameters():
    p.requires_grad = False

# Fresh DistilGPT-2 for CE run, another copy for KD run
student_ce_base = AutoModelForCausalLM.from_pretrained("distilgpt2")
student_kd_base = copy.deepcopy(student_ce_base)

print(f"  Teacher params: {sum(p.numel() for p in teacher.parameters()):,}")
print(f"  Student params: {sum(p.numel() for p in student_ce_base.parameters()):,}")

# Baseline student PPL (untrained)
student_ce_base.to(DEVICE)
baseline_ppl = eval_ppl(student_ce_base, val_ids)
student_ce_base.cpu()
print(f"\n  Baseline student PPL (no fine-tuning): {baseline_ppl:.1f}")

# ── Training loop ─────────────────────────────────────────────────────────────
def train(student_base, use_kd, label):
    student = student_base.to(DEVICE)
    opt = torch.optim.AdamW(student.parameters(), lr=LR)
    loss_hist, ppl_hist, step_hist = [], [], []

    for step in range(1, TRAIN_STEPS + 1):
        x, y = get_batch(train_ids)
        s_logits = student(x).logits      # (B, T, V)

        # Hard CE loss
        ce_loss = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), y.reshape(-1))

        if use_kd:
            with torch.no_grad():
                t_logits = teacher(x).logits   # (B, T, V)
            # Soft targets at temperature T
            s_soft = F.log_softmax(s_logits / TEMP, dim=-1)
            t_soft = F.softmax(t_logits   / TEMP, dim=-1)
            kd_loss = F.kl_div(s_soft, t_soft, reduction="batchmean") * (TEMP ** 2)
            loss = (1 - ALPHA) * ce_loss + ALPHA * kd_loss
        else:
            loss = ce_loss

        opt.zero_grad(); loss.backward(); opt.step()
        loss_hist.append(loss.item())

        if step % EVAL_STEPS == 0:
            ppl = eval_ppl(student, val_ids)
            ppl_hist.append(ppl); step_hist.append(step)
            print(f"  [{label}] step {step:3d} | loss={loss.item():.4f} | val_ppl={ppl:.1f}")

    student.cpu()
    return loss_hist, ppl_hist, step_hist

print(f"\n── Condition A: Hard CE (no distillation) ──────────────")
ce_loss, ce_ppl, ce_steps = train(student_ce_base, use_kd=False, label="CE")

print(f"\n── Condition B: Knowledge Distillation (T={TEMP}, α={ALPHA}) ──")
kd_loss, kd_ppl, kd_steps = train(student_kd_base, use_kd=True, label="KD")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
ax.plot(ce_loss, lw=1.2, color="#2563eb", alpha=0.5)
ax.plot(kd_loss, lw=1.2, color="#16a34a", alpha=0.5)
w = 15
def smooth(s): return np.convolve(s, np.ones(w)/w, mode="valid")
ax.plot(smooth(ce_loss), lw=2.5, color="#2563eb", label="Hard CE")
ax.plot(smooth(kd_loss), lw=2.5, color="#16a34a", label="KD (T=4, α=0.7)")
ax.set_xlabel("Step"); ax.set_ylabel("Training loss")
ax.set_title("Training Loss: Hard CE vs Knowledge Distillation", fontsize=10)
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1]
ax.axhline(baseline_ppl, color="grey", ls=":", lw=1.5, label=f"Baseline (no FT): {baseline_ppl:.0f}")
ax.plot(ce_steps, ce_ppl, "o-", lw=2, color="#2563eb", label="Hard CE")
ax.plot(kd_steps, kd_ppl, "s-", lw=2, color="#16a34a", label="KD (T=4, α=0.7)")
ax.set_xlabel("Step"); ax.set_ylabel("Validation perplexity")
ax.set_title("Validation PPL: Distillation Converges Faster\n"
             "Teacher's soft labels = richer signal than hard targets", fontsize=10)
ax.legend(); ax.grid(alpha=0.3)

fig.suptitle(f"Knowledge Distillation — GPT-2 Small → DistilGPT-2\n"
             f"Teacher frozen | {TRAIN_STEPS} steps | batch={BATCH} | seq={SEQ_LEN} | {DEVICE}",
             fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "distillation.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("\n  Saved -> distillation.png")

print()
print("=" * 58)
print("EXPERIMENT COMPLETE")
print("=" * 58)
print(f"  Baseline PPL          : {baseline_ppl:.1f}")
print(f"  Hard CE  final PPL    : {ce_ppl[-1]:.1f}")
print(f"  KD final PPL          : {kd_ppl[-1]:.1f}")
print(f"  KD advantage          : {ce_ppl[-1]-kd_ppl[-1]:+.1f} PPL")
print(f"\nPlots -> {PLOTS_DIR}/")
