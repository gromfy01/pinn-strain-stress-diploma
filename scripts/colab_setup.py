#!/usr/bin/env python3
"""
Ячейки для вставки в существующий ноутбук diploma_full_pipeline.ipynb
=====================================================================

Вставьте содержимое CELL_1 в самое начало ноутбука (после !pip install optuna).
Вставьте содержимое CELL_SAVE в самый конец ноутбука.

Или просто используйте standalone скрипт: scripts/colab_runner.py
"""

# ═══════════════════════════════════════════════════════════════════════════════
# CELL_1: Монтирование Google Drive + загрузка данных
# Вставить ПЕРЕД ячейкой загрузки данных (секция 1)
# ═══════════════════════════════════════════════════════════════════════════════

CELL_1 = '''
# ── Google Drive Setup ──
# Загрузите 4 pickle-файла в папку Google Drive: MyDrive/PINN_diploma/data/
# Или загрузите их напрямую через Colab (Files → Upload)

import os

DRIVE_FOLDER = "PINN_diploma"

try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    DRIVE_DATA = f"/content/drive/MyDrive/{DRIVE_FOLDER}/data"
    DRIVE_OUT  = f"/content/drive/MyDrive/{DRIVE_FOLDER}/results"

    if os.path.exists(DRIVE_DATA):
        DATA_PATH = DRIVE_DATA
        print(f"✓ Using Drive data: {DATA_PATH}")
    else:
        DATA_PATH = "/content/"
        print(f"⚠ Drive folder not found, using: {DATA_PATH}")
        print(f"  Upload pickle files via Colab sidebar (Files → Upload)")

    os.makedirs(DRIVE_OUT, exist_ok=True)
    print(f"✓ Results will be saved to: {DRIVE_OUT}")

except ImportError:
    DATA_PATH = "./data/"
    DRIVE_OUT  = "./results/"
    os.makedirs(DRIVE_OUT, exist_ok=True)
    print(f"💻 Local mode: data={DATA_PATH}, output={DRIVE_OUT}")
'''

# ═══════════════════════════════════════════════════════════════════════════════
# CELL_SMAPE: Добавить SMAPE метрику
# Вставить В ячейку compute_metrics (секция 2)
# ═══════════════════════════════════════════════════════════════════════════════

CELL_SMAPE = '''
# ── SMAPE (метрика от научника, zero-safe) ──
def smape(y_true, y_pred, eps=1e-8):
    """Symmetric Mean Absolute Percentage Error."""
    num = np.abs(y_true - y_pred)
    den = np.abs(y_true) + np.abs(y_pred) + eps
    return float(np.mean(2.0 * num / den))

# Добавить в compute_metrics() строки:
#   res[f"SMAPE_{c}"] = smape(y_true[:, i], y_pred[:, i])
#   res["SMAPE_all"] = smape(yf, pf)
'''

# ═══════════════════════════════════════════════════════════════════════════════
# CELL_SAVE: Сохранение всех результатов
# Вставить В КОНЕЦ ноутбука (после секции 9)
# ═══════════════════════════════════════════════════════════════════════════════

CELL_SAVE = '''
# ═══════════════════════════════════════════════════════════════
# 10. SAVE ALL RESULTS
# ═══════════════════════════════════════════════════════════════
import json

OUT_DIR = DRIVE_OUT if 'DRIVE_OUT' in dir() else "./results"
os.makedirs(f"{OUT_DIR}/metrics", exist_ok=True)
os.makedirs(f"{OUT_DIR}/checkpoints", exist_ok=True)
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)
os.makedirs(f"{OUT_DIR}/../configs", exist_ok=True)

# Metrics CSV
for name, metrics in [("stress", {"GBR": gbr_stress_m, "MLP": mlp_stress_m, "PINN": pinn_stress_m}),
                       ("strain", {"GBR": gbr_strain_m, "MLP": mlp_strain_m, "PINN": pinn_strain_m})]:
    rows = [{"Model": k, **v} for k, v in metrics.items()]
    pd.DataFrame(rows).set_index("Model").to_csv(f"{OUT_DIR}/metrics/comparison_{name}.csv")
    print(f"✓ Saved comparison_{name}.csv")

# Model checkpoints (PINN models — если они в переменных)
# torch.save(pinn_stress_model.state_dict(), f"{OUT_DIR}/checkpoints/pinn_stress.pt")
# torch.save(pinn_strain_model.state_dict(), f"{OUT_DIR}/checkpoints/pinn_strain.pt")
# print("✓ Saved model checkpoints")

# Figures (re-save with higher DPI)
# Все графики уже отрисованы выше; для сохранения на Drive
# оберните каждый plt.show() в fig.savefig(...) перед plt.show()

print(f"\\n✅ Results saved to: {OUT_DIR}")
'''

if __name__ == "__main__":
    print("=" * 60)
    print("  Ячейки для ноутбука diploma_full_pipeline.ipynb")
    print("=" * 60)
    print("\n📋 CELL_1 (начало ноутбука — Drive setup):")
    print(CELL_1)
    print("\n📋 CELL_SMAPE (добавить в секцию метрик):")
    print(CELL_SMAPE)
    print("\n📋 CELL_SAVE (конец ноутбука — сохранение):")
    print(CELL_SAVE)
    print("\n💡 Или используйте standalone скрипт: python scripts/colab_runner.py --help")
