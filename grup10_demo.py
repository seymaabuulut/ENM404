"""
ENM404 - Grup 10 | DEMO (Sunum icin)
Kucuk instance, canli cikti, ~10 saniye surer
"""

import random, time
import numpy as np

# ── Kucuk test verisi (tai20x5, bilinen en iyi: 1278) ───────────────────────
TIMES = [
    [54,83,15,71,77],[36,64,87,45,55],[53,60,97,10,38],
    [14,81,25,83,14],[79,13,55,96,99],[72,61,55,89,77],
    [28,10,56,40,65],[81,70,22,22,31],[53,72,96,34,84],
    [38,94,15,29,63],[31,95,62,50,97],[44,79,67,52,83],
    [64,90,96,82,39],[84,28,55,69,20],[30,59,27,14,28],
    [64,96,44,39,77],[77,19,73,35,71],[17,90,40,69,80],
    [69,73,25,76,41],[55,83,71,92,50],
]
BEST_KNOWN = 1278

# ── Fonksiyonlar ─────────────────────────────────────────────────────────────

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

def neh(times):
    n = len(times)
    order = sorted(range(n), key=lambda j: sum(times[j]), reverse=True)
    perm = [order[0]]
    for k in range(1, n):
        job = order[k]
        best_ms, best_pos = float('inf'), 0
        for pos in range(len(perm)+1):
            cand = perm[:pos] + [job] + perm[pos:]
            ms = makespan(cand, times)
            if ms < best_ms:
                best_ms, best_pos = ms, pos
        perm = perm[:best_pos] + [job] + perm[best_pos:]
    return perm

def swap(p):
    p = p[:]; i,j = random.sample(range(len(p)),2); p[i],p[j]=p[j],p[i]; return p
def insert(p):
    p = p[:]; job = p.pop(random.randint(0,len(p)-1)); p.insert(random.randint(0,len(p)),job); return p
def reverse_seg(p):
    p = p[:]; i,j = sorted(random.sample(range(len(p)),2)); p[i:j+1]=p[i:j+1][::-1]; return p
NEIGHBOURS = [swap, insert, reverse_seg]

def local_search(perm, times):
    best, best_ms = perm[:], makespan(perm, times)
    improved = True
    while improved:
        improved = False
        for i in range(len(perm)-1):
            for j in range(i+1, len(perm)):
                cand = best[:]; cand[i],cand[j] = cand[j],cand[i]
                ms = makespan(cand, times)
                if ms < best_ms:
                    best, best_ms = cand, ms
                    improved = True; break
            if improved: break
    return best, best_ms

# ── DEMO VNS (canli cikti ile) ───────────────────────────────────────────────

def vns_demo(times, max_time=10, seed=0):
    random.seed(seed)

    print("  Baslangic cozumu uretiliyor (NEH heuristik)...")
    cur = neh(times)
    cur_ms = makespan(cur, times)
    best_ms = cur_ms
    print(f"  NEH baslangic makespan : {cur_ms}")
    print(f"  Literaturde en iyi     : {BEST_KNOWN}")
    print(f"\n  VNS arama basliyor... ({max_time} saniye)\n")
    print(f"  {'Iterasyon':<12} {'Komşuluk':<14} {'Mevcut':<12} {'En iyi':<12} {'Gap%'}")
    print(f"  {'-'*60}")

    t0 = time.time()
    iterasyon = 0
    komsu_adi = ['Swap', 'Insert', 'Reverse']

    while time.time() - t0 < max_time:
        k = 0
        while k < 3 and time.time() - t0 < max_time:
            shaken = NEIGHBOURS[k](cur)
            imp, imp_ms = local_search(shaken, times)

            if imp_ms < cur_ms:
                cur, cur_ms = imp[:], imp_ms
                if cur_ms < best_ms:
                    best_ms = cur_ms
                    gap = (best_ms - BEST_KNOWN) / BEST_KNOWN * 100
                    print(f"  {iterasyon:<12} {komsu_adi[k]:<14} {cur_ms:<12} {best_ms:<12} %{gap:.2f}  <-- iyilesti!")
                k = 0
            else:
                k += 1

            iterasyon += 1

    gap_final = (best_ms - BEST_KNOWN) / BEST_KNOWN * 100
    sure = time.time() - t0

    print(f"\n  {'='*60}")
    print(f"  SONUC")
    print(f"  {'='*60}")
    print(f"  Toplam iterasyon : {iterasyon}")
    print(f"  Sure             : {sure:.1f} saniye")
    print(f"  VNS en iyi       : {best_ms}")
    print(f"  Literatur en iyi : {BEST_KNOWN}")
    print(f"  Optimality gap   : %{gap_final:.2f}")
    print(f"  {'='*60}")

# ── CALISTIR ─────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "="*62)
    print("  ENM404 | Grup 10 | Flow-Shop VNS  — CANLI DEMO")
    print("  Instance: tai20x5 | 20 is x 5 makine")
    print("="*62 + "\n")
    vns_demo(TIMES, max_time=10, seed=42)
    print("\n  Demo tamamlandi.")
