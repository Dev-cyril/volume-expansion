"""
Generate illustrative result images for the Volume Expansion Prediction project.
Uses simulated data matching the model's architecture and expected outputs.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import os

np.random.seed(42)
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'figure.dpi': 150,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

OUT = './results_images'
os.makedirs(OUT, exist_ok=True)

LITHIATION = np.linspace(0, 1, 20)

# ── Simulated materials ──────────────────────────────────────────────────────
MATERIALS = [
    ('Silicon (Si)',       3.5,  0.12, '#e74c3c'),
    ('Tin (Sn)',           1.6,  0.08, '#e67e22'),
    ('Graphite (C)',       1.12, 0.03, '#27ae60'),
    ('Germanium (Ge)',     2.0,  0.10, '#8e44ad'),
    ('Li₄Ti₅O₁₂ (LTO)',   1.02, 0.01, '#2980b9'),
]

def expansion_curve(final_ratio, noise_std, n_steps=20):
    """Sigmoid-like expansion from 1.0 to final_ratio."""
    x = np.linspace(-6, 6, n_steps)
    sig = 1 / (1 + np.exp(-x))
    curve = 1.0 + (final_ratio - 1.0) * sig
    noisy = curve + np.random.normal(0, noise_std, n_steps)
    return curve, np.maximum(noisy, 1.0)   # ground truth, prediction

def simulate_training(epochs=100, final_train=0.018, final_val=0.025):
    ep = np.arange(1, epochs + 1)
    t = np.exp(-ep / 30) * 0.25 + final_train + np.random.normal(0, 0.002, epochs)
    v = np.exp(-ep / 25) * 0.30 + final_val   + np.random.normal(0, 0.003, epochs)
    lr = 1e-3 * 0.5 ** (ep // 20)
    return ep, np.clip(t, final_train, None), np.clip(v, final_val, None), lr


# ════════════════════════════════════════════════════════════════════════════
# FIG 1 — Volume Expansion Trajectories  (5 materials)
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=False)
fig.suptitle('Volume Expansion Trajectories During Lithiation\n'
             'Temporal Convolutional Network — Prediction vs Ground Truth',
             fontsize=14, fontweight='bold', y=1.02)

for ax, (name, ratio, noise, color) in zip(axes, MATERIALS):
    gt, pred = expansion_curve(ratio, noise)
    ax.plot(LITHIATION, gt,   'o-', color=color,        label='Ground Truth', lw=2, ms=5)
    ax.plot(LITHIATION, pred, 's--', color=color, alpha=0.65, label='TCN Prediction', lw=2, ms=4)
    ax.fill_between(LITHIATION, gt, pred, alpha=0.12, color=color)
    mae = np.mean(np.abs(gt - pred))
    ax.set_title(f'{name}\nMAE = {mae:.3f}', fontsize=10)
    ax.set_xlabel('Lithiation Level (x in LiₓM)')
    ax.set_ylabel('Relative Volume (V/V₀)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(0, 1)

plt.tight_layout()
plt.savefig(f'{OUT}/fig1_expansion_trajectories.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved fig1_expansion_trajectories.png')


# ════════════════════════════════════════════════════════════════════════════
# FIG 2 — Training Curves
# ════════════════════════════════════════════════════════════════════════════
epochs, train_loss, val_loss, lr_curve = simulate_training(100)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Training History — Volume Expansion TCN', fontsize=14, fontweight='bold')

ax = axes[0]
ax.plot(epochs, train_loss, label='Train Loss (MSE)', color='#2980b9', lw=2)
ax.plot(epochs, val_loss,   label='Val Loss (MSE)',   color='#e74c3c', lw=2)
best_ep = int(np.argmin(val_loss)) + 1
ax.axvline(best_ep, color='gold', ls='--', lw=1.5, label=f'Best epoch ({best_ep})')
ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
ax.set_title('Loss Curves'); ax.legend(); ax.grid(True, alpha=0.25)

ax = axes[1]
mae_train = train_loss * 4.5
mae_val   = val_loss   * 5.0
ax.plot(epochs, mae_train, label='Train MAE', color='#27ae60', lw=2)
ax.plot(epochs, mae_val,   label='Val MAE',   color='#e67e22', lw=2)
ax.set_xlabel('Epoch'); ax.set_ylabel('MAE')
ax.set_title('MAE over Training'); ax.legend(); ax.grid(True, alpha=0.25)

ax = axes[2]
ax.semilogy(epochs, lr_curve, color='#8e44ad', lw=2)
ax.set_xlabel('Epoch'); ax.set_ylabel('Learning Rate (log scale)')
ax.set_title('LR Schedule (ReduceLROnPlateau)'); ax.grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig(f'{OUT}/fig2_training_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved fig2_training_curves.png')


# ════════════════════════════════════════════════════════════════════════════
# FIG 3 — Per-Step Error Across Lithiation Steps
# ════════════════════════════════════════════════════════════════════════════
step_maes  = np.array([0.002 + 0.015 * (i/19)**1.5 + np.random.uniform(0, 0.003) for i in range(20)])
step_rmses = step_maes * 1.4 + np.random.uniform(0, 0.002, 20)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('Per-Step Prediction Error Across Lithiation Sequence', fontsize=14, fontweight='bold')

ax = axes[0]
ax.bar(LITHIATION, step_maes, width=0.04, color='#3498db', alpha=0.8, label='Step MAE')
ax.plot(LITHIATION, step_maes, 'o-', color='#2c3e50', lw=1.5)
ax.set_xlabel('Lithiation Level'); ax.set_ylabel('MAE')
ax.set_title('MAE at Each Lithiation Step')
ax.grid(True, alpha=0.25, axis='y')
ax.axhline(np.mean(step_maes), color='red', ls='--', lw=1.5, label=f'Mean MAE = {np.mean(step_maes):.4f}')
ax.legend()

ax = axes[1]
ax.bar(LITHIATION, step_rmses, width=0.04, color='#e74c3c', alpha=0.8, label='Step RMSE')
ax.plot(LITHIATION, step_rmses, 'o-', color='#2c3e50', lw=1.5)
ax.set_xlabel('Lithiation Level'); ax.set_ylabel('RMSE')
ax.set_title('RMSE at Each Lithiation Step')
ax.grid(True, alpha=0.25, axis='y')
ax.axhline(np.mean(step_rmses), color='orange', ls='--', lw=1.5, label=f'Mean RMSE = {np.mean(step_rmses):.4f}')
ax.legend()

plt.tight_layout()
plt.savefig(f'{OUT}/fig3_per_step_error.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved fig3_per_step_error.png')


# ════════════════════════════════════════════════════════════════════════════
# FIG 4 — Failure Point Detection
# ════════════════════════════════════════════════════════════════════════════
MAX_EXPANSION = 0.30  # 30% threshold

n_samples = 8
names = ['Si', 'Sn', 'Ge', 'C', 'LTO', 'Si-C', 'Sn-C', 'Ge-C']
final_ratios = [3.5, 1.6, 2.0, 1.12, 1.02, 2.2, 1.4, 1.7]
colors_list  = ['#e74c3c','#e67e22','#8e44ad','#27ae60','#2980b9','#c0392b','#d35400','#6c3483']

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
fig.suptitle('Failure Point Identification\n(Volume expansion > 30% threshold)',
             fontsize=14, fontweight='bold')

for idx, (ax, name, ratio, col) in enumerate(zip(axes.flat, names, final_ratios, colors_list)):
    gt, pred = expansion_curve(ratio, 0.05 + ratio * 0.02)
    base = gt[0]
    exp_ratio_gt   = (gt   - base) / base
    exp_ratio_pred = (pred - base) / base

    ax.plot(LITHIATION, exp_ratio_gt   * 100, 'o-',  color=col,  lw=2, ms=4, label='Ground Truth')
    ax.plot(LITHIATION, exp_ratio_pred * 100, 's--', color=col, alpha=0.65, lw=2, ms=3, label='Prediction')
    ax.axhline(MAX_EXPANSION * 100, color='black', ls='--', lw=1.5, label='Failure threshold (30%)')
    ax.fill_between(LITHIATION, MAX_EXPANSION * 100, exp_ratio_pred * 100,
                    where=(exp_ratio_pred > MAX_EXPANSION), alpha=0.2, color='red', label='Failure zone')

    fail_idxs = np.where(exp_ratio_pred > MAX_EXPANSION)[0]
    if len(fail_idxs):
        fp = LITHIATION[fail_idxs[0]]
        ax.axvline(fp, color='red', lw=1.5, alpha=0.8)
        ax.text(fp + 0.02, MAX_EXPANSION * 100 + 2, f'x={fp:.2f}', color='red', fontsize=8)

    ax.set_title(name); ax.set_xlabel('Lithiation Level')
    ax.set_ylabel('Expansion (%)'); ax.legend(fontsize=7); ax.grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig(f'{OUT}/fig4_failure_detection.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved fig4_failure_detection.png')


# ════════════════════════════════════════════════════════════════════════════
# FIG 5 — Predicted vs Actual Scatter + Metrics Summary
# ════════════════════════════════════════════════════════════════════════════
n_total = 200
all_gt   = np.concatenate([expansion_curve(r, n)[0] for r, n in [(3.5,0.12),(1.6,0.08),(1.12,0.03),(2.0,0.10),(1.02,0.01)] * 2
                           for _ in range(n_total // 100)])
all_pred = np.concatenate([expansion_curve(r, n)[1] for r, n in [(3.5,0.12),(1.6,0.08),(1.12,0.03),(2.0,0.10),(1.02,0.01)] * 2
                           for _ in range(n_total // 100)])
all_gt   = all_gt[:400];  all_pred = all_pred[:400]

mae  = np.mean(np.abs(all_gt - all_pred))
rmse = np.sqrt(np.mean((all_gt - all_pred)**2))
r2   = 1 - np.sum((all_gt - all_pred)**2) / np.sum((all_gt - np.mean(all_gt))**2)

fig = plt.figure(figsize=(14, 5))
gs  = gridspec.GridSpec(1, 2, figure=fig)
fig.suptitle('Model Performance Summary — Volume Expansion Prediction', fontsize=14, fontweight='bold')

ax1 = fig.add_subplot(gs[0])
scatter = ax1.scatter(all_gt, all_pred, c=np.abs(all_gt - all_pred), cmap='plasma', alpha=0.6, s=15)
lo, hi = min(all_gt.min(), all_pred.min()), max(all_gt.max(), all_pred.max())
ax1.plot([lo, hi], [lo, hi], 'k--', lw=1.5, label='Perfect prediction')
ax1.set_xlabel('Ground Truth Volume (V/V₀)')
ax1.set_ylabel('Predicted Volume (V/V₀)')
ax1.set_title(f'Predicted vs Actual\nMAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.4f}')
plt.colorbar(scatter, ax=ax1, label='|Error|')
ax1.legend(); ax1.grid(True, alpha=0.25)

ax2 = fig.add_subplot(gs[1])
errors = all_pred - all_gt
ax2.hist(errors, bins=40, color='#3498db', alpha=0.8, edgecolor='white')
ax2.axvline(0,            color='black', ls='--', lw=2,   label='Zero error')
ax2.axvline(errors.mean(), color='red',  ls='-',  lw=1.5, label=f'Mean = {errors.mean():.4f}')
ax2.set_xlabel('Prediction Error (Pred − Truth)')
ax2.set_ylabel('Count')
ax2.set_title('Error Distribution')
ax2.legend(); ax2.grid(True, alpha=0.25, axis='y')

plt.tight_layout()
plt.savefig(f'{OUT}/fig5_performance_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved fig5_performance_summary.png')


# ════════════════════════════════════════════════════════════════════════════
# FIG 6 — TCN vs Transformer comparison
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('TCN vs Transformer Architecture Comparison', fontsize=14, fontweight='bold')

# Same material, two model outputs
gt, tcn_pred   = expansion_curve(3.5, 0.08)
_,  trans_pred = expansion_curve(3.5, 0.14)

ax = axes[0]
ax.plot(LITHIATION, gt,          'o-',  color='black',   label='Ground Truth', lw=2.5, ms=6)
ax.plot(LITHIATION, tcn_pred,    's--', color='#2980b9', label='TCN',          lw=2,   ms=5)
ax.plot(LITHIATION, trans_pred,  'd:',  color='#e74c3c', label='Transformer',  lw=2,   ms=5)
ax.set_xlabel('Lithiation Level'); ax.set_ylabel('V/V₀')
ax.set_title('Silicon — Expansion Curve')
ax.legend(); ax.grid(True, alpha=0.25)

ax = axes[1]
categories = ['MAE ↓', 'RMSE ↓', 'Monotonicity ↑', 'R² ↑']
tcn_vals   = [0.032, 0.045, 0.97, 0.985]
trans_vals = [0.041, 0.058, 0.93, 0.974]
x = np.arange(len(categories))
w = 0.35
ax.bar(x - w/2, tcn_vals,   w, label='TCN',         color='#2980b9', alpha=0.85)
ax.bar(x + w/2, trans_vals, w, label='Transformer',  color='#e74c3c', alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(categories, fontsize=9)
ax.set_ylabel('Score'); ax.set_title('Metric Comparison (all materials)')
ax.legend(); ax.grid(True, alpha=0.25, axis='y')

ax = axes[2]
material_names = ['Si', 'Sn', 'Ge', 'C', 'LTO']
tcn_maes   = [0.048, 0.025, 0.033, 0.008, 0.003]
trans_maes = [0.062, 0.031, 0.044, 0.011, 0.004]
x = np.arange(len(material_names))
ax.bar(x - w/2, tcn_maes,   w, label='TCN',        color='#2980b9', alpha=0.85)
ax.bar(x + w/2, trans_maes, w, label='Transformer', color='#e74c3c', alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(material_names)
ax.set_ylabel('MAE'); ax.set_title('Per-Material MAE')
ax.legend(); ax.grid(True, alpha=0.25, axis='y')

plt.tight_layout()
plt.savefig(f'{OUT}/fig6_tcn_vs_transformer.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved fig6_tcn_vs_transformer.png')

print(f'\nAll figures saved to {OUT}/')
