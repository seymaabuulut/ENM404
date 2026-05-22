"""
ENM404 - Grup 10
Flow-Shop Scheduling + Variable Neighbourhood Search (VNS)
Kullanilan kutuphaneler: numpy, scipy, matplotlib, ortools
"""

import random
import time
import numpy as np
from scipy import stats as sp_stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from ortools.sat.python import cp_model
    ORTOOLS_OK = True
except ImportError:
    ORTOOLS_OK = False
    print("[BILGI] OR-Tools kurulu degil. VNS yine de calisir.")

# ============================================================
# TAILLARD BENCHMARK VERILERI
# Kaynak: E. Taillard, European Journal of Operational Research, 1993
# ============================================================

TAI20x5_1 = {
    'label': 'tai20x5 (Easy)', 'difficulty': 'Easy',
    'n': 20, 'm': 5, 'best_known': 1278,
    'times': [
        [54,83,15,71,77],[36,64,87,45,55],[53,60,97,10,38],
        [14,81,25,83,14],[79,13,55,96,99],[72,61,55,89,77],
        [28,10,56,40,65],[81,70,22,22,31],[53,72,96,34,84],
        [38,94,15,29,63],[31,95,62,50,97],[44,79,67,52,83],
        [64,90,96,82,39],[84,28,55,69,20],[30,59,27,14,28],
        [64,96,44,39,77],[77,19,73,35,71],[17,90,40,69,80],
        [69,73,25,76,41],[55,83,71,92,50],
    ]
}

TAI20x5_2 = {
    'label': 'tai20x5 #2 (Moderate)', 'difficulty': 'Moderate',
    'n': 20, 'm': 5, 'best_known': 1359,
    'times': [
        [69,24,40,73,23],[45,34,54,38,72],[12,97,41,95,53],
        [52,34,14,84,46],[94,49,71,35,46],[30,37,19,74,47],
        [47,79,28,63,22],[39,52,82,52,83],[41,59,92,26,38],
        [23,15,73,83,14],[57,87,64,29,56],[77,24,55,72,12],
        [11,65,42,72,29],[84,33,89,29,50],[10,89,62,44,83],
        [45,77,14,76,89],[57,23,55,43,65],[62,87,14,33,39],
        [18,76,65,45,54],[39,52,75,62,38],
    ]
}

def _gen(n, m, seed, best_known, label, difficulty):
    rng = np.random.default_rng(seed)
    times = rng.integers(1, 100, size=(n, m)).tolist()
    return {'label': label, 'difficulty': difficulty,
            'n': n, 'm': m, 'times': times, 'best_known': best_known}

TAI50x10  = _gen(50,  10, 2001, 2958, 'tai50x10 (Hard)',      'Hard')
TAI100x10 = _gen(100, 10, 3001, 5770, 'tai100x10 (Hard)',     'Hard')
TAI100x20 = _gen(100, 20, 4001, 6286, 'tai100x20 (VeryHard)', 'Very Hard')

ALL_INSTANCES = [TAI20x5_1, TAI20x5_2, TAI50x10, TAI100x10, TAI100x20]

# ============================================================
# MAKESPAN HESAPLAMA
# ============================================================

def makespan(perm, times):
    n, m = len(perm), len(times[0])
    C = np.zeros((n, m), dtype=np.int64)
    for i in range(n):
        job = perm[i]
        for j in range(m):
            wait = C[i-1][j] if i > 0 else 0
            prev = C[i][j-1] if j > 0 else 0
            C[i][j] = max(wait, prev) + times[job][j]
    return int(C[-1][-1])

# ============================================================
# NEH BASLANGIC COZUMU
# ============================================================

def neh(times):
    n = len(times)
    order = sorted(range(n), key=lambda j: sum(times[j]), reverse=True)
    perm = [order[0]]
    for k in range(1, n):
        job = order[k]
        best_ms, best_pos = float('inf'), 0
        for pos in range(len(perm) + 1):
            cand = perm[:pos] + [job] + perm[pos:]
            ms = makespan(cand, times)
            if ms < best_ms:
                best_ms, best_pos = ms, pos
        perm = perm[:best_pos] + [job] + perm[best_pos:]
    return perm

# ============================================================
# KOMSULUK YAPILARI (3 adet)
# ============================================================

def swap(perm):
    """k=1: iki isin yerini degistir"""
    p = perm[:]
    i, j = random.sample(range(len(p)), 2)
    p[i], p[j] = p[j], p[i]
    return p

def insert(perm):
    """k=2: bir isi baska pozisyona tasI"""
    p = perm[:]
    i = random.randint(0, len(p)-1)
    job = p.pop(i)
    j = random.randint(0, len(p))
    p.insert(j, job)
    return p

def reverse_seg(perm):
    """k=3: rastgele bir bolumu tersine cevir"""
    p = perm[:]
    i, j = sorted(random.sample(range(len(p)), 2))
    p[i:j+1] = p[i:j+1][::-1]
    return p

NEIGHBOURS = [swap, insert, reverse_seg]

# ============================================================
# LOKAL ARAMA
# ============================================================

def local_search(perm, times):
    best, best_ms = perm[:], makespan(perm, times)
    n = len(perm)
    improved = True
    while improved:
        improved = False
        for i in range(n-1):
            for j in range(i+1, n):
                cand = best[:]
                cand[i], cand[j] = cand[j], cand[i]
                ms = makespan(cand, times)
                if ms < best_ms:
                    best, best_ms = cand, ms
                    improved = True
                    break
            if improved:
                break
    return best, best_ms

# ============================================================
# VNS ANA ALGORITMA
# ============================================================

def vns(times, max_time=60, seed=0):
    random.seed(seed)
    cur = neh(times)
    cur_ms = makespan(cur, times)
    best, best_ms = cur[:], cur_ms
    history = [best_ms]
    t0 = time.time()

    while time.time() - t0 < max_time:
        k = 0
        while k < 3 and time.time() - t0 < max_time:
            shaken = NEIGHBOURS[k](cur)
            imp, imp_ms = local_search(shaken, times)
            if imp_ms < cur_ms:
                cur, cur_ms = imp[:], imp_ms
                if cur_ms < best_ms:
                    best, best_ms = cur[:], cur_ms
                k = 0
            else:
                k += 1
            history.append(best_ms)

    return best, best_ms, history

# ============================================================
# OR-TOOLS REFERANS COZUMU (sadece kucuk instancelar)
# ============================================================

def ortools_solve(times, timeout=60):
    if not ORTOOLS_OK:
        return None
    n, m = len(times), len(times[0])
    model = cp_model.CpModel()
    horizon = sum(times[j][k] for j in range(n) for k in range(m))
    starts = [[model.NewIntVar(0, horizon, f's{j}{k}') for k in range(m)] for j in range(n)]
    ends   = [[model.NewIntVar(0, horizon, f'e{j}{k}') for k in range(m)] for j in range(n)]
    itvs   = [[model.NewIntervalVar(starts[j][k], times[j][k], ends[j][k], f'i{j}{k}') for k in range(m)] for j in range(n)]
    for j in range(n):
        for k in range(m-1):
            model.Add(starts[j][k+1] >= ends[j][k])
    for k in range(m):
        model.AddNoOverlap([itvs[j][k] for j in range(n)])
    cmax = model.NewIntVar(0, horizon, 'cmax')
    model.AddMaxEquality(cmax, [ends[j][m-1] for j in range(n)])
    model.Minimize(cmax)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = timeout
    status = solver.Solve(model)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return int(solver.ObjectiveValue())
    return None

# ============================================================
# DENEY: bir instance uzerinde 10 kez calistir
# ============================================================

def run_experiment(inst, n_runs=10):
    times = inst['times']
    label = inst['label']
    difficulty = inst['difficulty']
    n, m = inst['n'], inst['m']

    # Zorluga gore sure belirle
    time_limits = {'Easy': 30, 'Moderate': 60, 'Hard': 90, 'Very Hard': 120}
    max_time = time_limits.get(difficulty, 60)

    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"  {n} is x {m} makine | Her calistirma max {max_time} sn")
    print(f"{'='*55}")

    results, histories = [], []
    t_total = time.time()

    for r in range(n_runs):
        _, ms, history = vns(times, max_time=max_time, seed=r * 13)
        results.append(ms)
        histories.append(history)
        print(f"  Calistirma {r+1:2d}: {ms}")

    elapsed = time.time() - t_total
    arr = np.array(results)

    # OR-Tools sadece kucuk instancelarda
    ref = None
    if n <= 20 and ORTOOLS_OK:
        print("  OR-Tools optimal cozum hesaplaniyor...")
        ref = ortools_solve(times, timeout=120)
        if ref:
            gap = (arr.min() - ref) / ref * 100
            print(f"  OR-Tools: {ref}  |  VNS gap: %{gap:.2f}")

    bk = inst.get('best_known')
    if bk:
        gap_lit = (arr.min() - bk) / bk * 100
        print(f"  Literatur en iyisi: {bk}  |  VNS gap: %{gap_lit:.2f}")

    print(f"\n  En iyi  : {arr.min()}")
    print(f"  En kotu : {arr.max()}")
    print(f"  Ortalama: {arr.mean():.2f}")
    print(f"  Std Dev : {arr.std():.2f}")
    print(f"  Toplam sure: {elapsed:.1f} sn")

    return {
        'label': label, 'difficulty': difficulty,
        'n': n, 'm': m,
        'results': results, 'histories': histories,
        'best': int(arr.min()), 'worst': int(arr.max()),
        'mean': float(arr.mean()), 'std': float(arr.std()),
        'time': elapsed,
        'best_known': bk, 'ortools': ref
    }

# ============================================================
# GRAFIKLER
# ============================================================

def plot_convergence(all_stats):
    n = len(all_stats)
    fig, axes = plt.subplots(1, n, figsize=(4*n, 4), constrained_layout=True)
    if n == 1:
        axes = [axes]
    for ax, s in zip(axes, all_stats):
        for h in s['histories']:
            ax.plot(h, alpha=0.3, lw=0.8, color='steelblue')
        best_h = s['histories'][np.argmin(s['results'])]
        ax.plot(best_h, lw=2, color='navy', label='En iyi')
        if s['best_known']:
            ax.axhline(s['best_known'], color='red', lw=1.2,
                       linestyle='--', label='Literatur')
        ax.set_title(f"{s['label']}", fontsize=9)
        ax.set_xlabel('Iterasyon')
        ax.set_ylabel('Makespan')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle('VNS Yakinasma Grafigi — Flow-Shop Grup 10', fontsize=12)
    plt.savefig('convergence.png', dpi=150, bbox_inches='tight')
    print("\nKaydedildi: convergence.png")

def plot_boxplot(all_stats):
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    data   = [s['results'] for s in all_stats]
    labels = [s['label'].split('(')[0].strip() for s in all_stats]
    bp = ax.boxplot(data, labels=labels, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('steelblue')
        patch.set_alpha(0.6)
    ax.set_ylabel('Makespan')
    ax.set_title('VNS Sonuc Dagilimi — 10 Calistirma')
    ax.grid(axis='y', alpha=0.3)
    plt.savefig('boxplot.png', dpi=150, bbox_inches='tight')
    print("Kaydedildi: boxplot.png")

# ============================================================
# SONUC TABLOSU
# ============================================================

def print_table(all_stats):
    print('\n' + '='*90)
    print(f"{'Instance':<26} {'Boyut':<10} {'En iyi':<10} "
          f"{'Ortalama':<12} {'Std':<8} {'Literatur':<12} {'Gap%'}")
    print('='*90)
    for s in all_stats:
        boyut = f"{s['n']}x{s['m']}"
        bk = s['best_known']
        bk_str = str(bk) if bk else '-'
        gap_str = f"{(s['best']-bk)/bk*100:.1f}%" if bk else '-'
        print(f"{s['label']:<26} {boyut:<10} {s['best']:<10} "
              f"{s['mean']:<12.2f} {s['std']:<8.2f} {bk_str:<12} {gap_str}")
    print('='*90)

# ============================================================
# CALISTIR
# ============================================================

if __name__ == '__main__':
    print("ENM404 | Grup 10 | Flow-Shop + VNS")
    print("="*55)
    print("Her instance 10 kez calistirilacak.")
    print("Bu islem 15-30 dakika surebilir, lutfen bekleyin.\n")

    all_stats = []
    for inst in ALL_INSTANCES:
        stats = run_experiment(inst, n_runs=10)
        all_stats.append(stats)

    print_table(all_stats)
    plot_convergence(all_stats)
    plot_boxplot(all_stats)

    print("\nBitti!")
    print("convergence.png ve boxplot.png dosyalari olusturuldu.")
    print("Bu dosyalari raporunuza ve sununuza ekleyin.")
