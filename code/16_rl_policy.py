"""16단계: 디지털 트윈 위의 폐루프 의사결정 — 강화학습(진화 전략 정책 탐색)으로 구청 상권 안정 정책 학습

의사결정 문제 (마르코프 결정 과정, 연 단위)
  에이전트   성동구청 상권 정책 담당. 2027~2030년 매년 4월 1일 한 번 결정(T = 4)
  상태 s_t   트윈이 동기화한 영업 점포 전체와 직전 해 지표: 점포별 예상 폐업확률 p̂_i(점추정 계수, 점포 고유 위험 u_i는 모름),
             이웃 파급 spill̂_i, 200m 음식점 수, 신규 여부, 동별 직전 폐업률·점포 수, 직전 해 진입/폐업 비율, 직전 해 미충원 공실, 남은 예산
  행동 a_t   (1) 올해 쓸 예산 n_t (페이싱)  (2) R:V 배분  (3) R 대상 점포  (4) V의 동별 배정
             R 경영안정 지원: 점포 1곳의 그해 위험 × ψ                                   → 폐업 flow 직접 감소
             V 공실 재입점 매칭: 동 k에 1단위마다 확률 κ로 그해 남은 공실에 신규 점포 1곳 → B2 공실 재진입 고리 강화
  예산       4년 합계 600단위(연평균 150). 남은 예산은 마지막 결정 해(2030)에 모두 씀
  보상       r_t = −(폐업_t + ω·미충원 공실_t), ω = 0.5     (미충원 공실 = 그해 폐업 − 그해 공실을 채운 신규 점포)
             2031~2032년은 정책 없이 진행하며 보상에 포함(지원이 폐업을 '미루기만' 하는 효과를 걸러냄).
             v1(2030년에서 끊은 보상)에서 RL이 예산 80%를 2030년에 몰아 쓰는 지평 끝 착시를 학습해 이렇게 고침 → outputs/twin_rl/v1_horizon2030_*
             v2(2032년까지 집계)에서도 89%를 2030년에 씀 → 유한 지평에서 '폐업 수'는 늦은 지원일수록 미룬 폐업이 지평 밖으로 빠져 유리하고,
             '영업 점포-연'으로 바꾸면 반대로 이른 지원이 유리 → 페이싱 결론은 평가 방식의 산물이므로 v3에서 균등 배분으로 고정(FIXPACE=1) → v2_pacing/
  도메인 랜덤화(에피소드마다)  위험 계수 ~ 추정 분포, 연도 드리프트 δ_t ~ N(0, 0.145), 진입 탄력성·연도 충격,
             점포 고유 위험 σ_u ~ U(0, 1.1)(15단계 AUC 보정 범위), 위험 점수 과신 보정 s ~ U(0.55, 0.80)(15단계 3'), ψ ~ U(0.60, 0.85), κ ~ U(0.20, 0.50),
             진입 충격: 확률 0.4로 임의 연도부터 진입 수준 ln μ에 U(−0.45, −0.15)(2026년 실제 충격 ≈ −0.25)

정책 (해석 가능한 매개변수 정책, θ 13개)
  페이싱  n_t = 남은 예산 × min(1, exp(θ0 + θ1·(평균 p̂ − 0.11)·10) / (T − t))
  배분    V 비율 v_t = σ(θ2 + θ3·(1 − 직전 진입/폐업) + θ4·직전 미충원 공실/100)        ← 진입 충격에 반응하는 폐루프 규칙
  R 대상  score_i = θ5·z(p̂) + θ6·z(spill̂) + θ7·z(ln(1+BIZ)) + θ8·[신규] + θ9·z(동 폐업률) 상위
  V 배정  동 k 비중 ∝ exp(θ10·z(동 폐업률) + θ11·z(ln 동 점포 수) + θ12·z(동 폐업률 × 점포 수))
  학습    진화 전략(Salimans et al. 2017; 대칭 섭동 + 공통 난수 + Adam)

비교 정책 (같은 예산)
  NONE        지원 없음
  RISK        전부 R, 예상 폐업확률 상위(상권분석식 '위험 점수'), 균등 페이싱
  GREEDY      전부 R, 1년 한계효과 Δp̂·(1 + spill̂) 상위(집적 파급까지 고려)
  VAC         전부 V, 동별 직전 폐업 수 비례
  MIX_s       고정 V 비율 s ∈ {0.25, 0.5, 0.75}(R은 RISK, V는 VAC 규칙) — 열린 루프 규칙 중 최선이 폐루프 RL의 비교 기준
  RL          학습된 정책

출력  outputs/twin_rl/rl_train.csv, rl_policy.json, rl_eval.csv, rl_summary.csv
실행  ITERS=120 POP=24 NEVAL=300 python code/16_rl_policy.py   (2코어 약 10분)
"""
import os, sys, json, time, importlib.util, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_s = importlib.util.spec_from_file_location('tw', os.path.join(W, 'code', '15_digital_twin.py')); tw = importlib.util.module_from_spec(_s); _s.loader.exec_module(tw)
OUT = tw.OUT
BUDGET = int(os.environ.get('BUDGET', 600)); PSI_HAT = 0.75
STEPS = [2027, 2028, 2029, 2030, 2031, 2032]; START = 2026; NDEC = 4      # 결정 2027~2030, 성과 집계 2032까지
FIXPACE = os.environ.get('FIXPACE', '1') == '1'   # v3: 페이싱은 평가 지평에 따라 결론이 뒤집혀(2030 끝: 80% 몰아쓰기, 2032 끝: 89%) 학습에서 제외, 균등 배분
NPAR = 13; OMEGA = float(os.environ.get('OMEGA', 0.5))
ITERS = int(os.environ.get('ITERS', 60)); POP = int(os.environ.get('POP', 12)); NEVAL = int(os.environ.get('NEVAL', 300))

def z(v):
    s = v.std(); return (v - v.mean()) / s if s > 0 else v * 0

# ------------------------------------------------------------------ 정책
def alloc(w, n):
    """비중 w로 정수 n단위를 동에 배정(최대 나머지 방식)"""
    w = np.maximum(np.asarray(w, float), 0); w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
    q = w * n; u = np.floor(q).astype(int); r = int(n - u.sum())
    if r > 0: u[np.argsort(-(q - u))[:r]] += 1
    return u

def make_policy(kind, theta=None, seed=0):
    rng = np.random.default_rng(seed)
    def even(o, rem): return rem if o['t'] == o['T'] - 1 else int(round(rem / (o['T'] - o['t'])))
    def pick(score, n): return np.argsort(-score)[:max(0, min(n, len(score)))]
    exp_vac = lambda o: o['dong_rate'] * o['stock_dong']                     # 동별 예상 공실(직전 폐업률 × 점포 수)
    nd = len(tw.DONGS); none_v = np.zeros(nd, int)
    if kind == 'NONE': return None
    if kind == 'RANDOM': return lambda o, rem: (rng.choice(o['n'], even(o, rem), replace=False), none_v)
    if kind == 'RISK': return lambda o, rem: (pick(o['p'], even(o, rem)), none_v)
    if kind == 'GREEDY':
        def g(o, rem):
            dp = o['p'] - (1 - (1 - o['p']) ** PSI_HAT); return pick(dp * (1 + o['spill']), even(o, rem)), none_v
        return g
    if kind == 'VAC': return lambda o, rem: (np.array([], int), alloc(exp_vac(o), even(o, rem)))
    if kind.startswith('MIX'):
        sv = float(kind.split('_')[1])
        def mx(o, rem):
            n = even(o, rem); nv = int(round(n * sv)); return pick(o['p'], n - nv), alloc(exp_vac(o), nv)
        return mx
    if kind == 'RL':
        th = np.asarray(theta, float)
        def f(o, rem):
            if FIXPACE: n = even(o, rem)
            else: n = rem if o['t'] == o['T'] - 1 else int(round(rem * min(1.0, np.exp(th[0] + th[1] * (o['p'].mean() - 0.11) * 10) / (o['T'] - o['t']))))
            v = 1 / (1 + np.exp(-(th[2] + th[3] * (1 - o['e_ratio']) + th[4] * o['unfilled_prev'] / 100)))
            nv = int(round(n * v))
            s = th[5] * z(o['p']) + th[6] * z(o['spill']) + th[7] * z(np.log1p(o['biz'])) + th[8] * (o['ent'] == 1) + th[9] * z(o['dong_clos'])
            ev = exp_vac(o); wv = np.exp(np.clip(th[10] * z(o['dong_rate']) + th[11] * z(np.log1p(o['stock_dong'])) + th[12] * z(ev), -20, 20))
            return pick(s, n - nv), alloc(wv, nv)
        return f
    raise ValueError(kind)

# ------------------------------------------------------------------ 세계(도메인 랜덤화)
CTX = {}
def init(cfg=None):
    cfg = cfg or {}
    CTX['hz'] = tw.fit_hazard(cfg.get('hz_years', tw.sd.YEARS)); CTX['em'] = tw.fb.entry_model(cfg.get('em_year', 2026))
    CTX['start'] = cfg.get('start', START); CTX['steps'] = cfg.get('steps', STEPS); CTX['ndec'] = cfg.get('ndec', NDEC)

def world(seed, **over):
    r = np.random.default_rng(90_000 + seed)
    kw = dict(sigma_u=r.uniform(0, 1.1), psi=r.uniform(0.60, 0.85), kappa=r.uniform(0.20, 0.50), calib_s=r.uniform(0.55, 0.80),
              shock=(int(r.integers(0, CTX['ndec'])), r.uniform(-0.45, -0.15)) if r.random() < 0.4 else None, n_dec=CTX['ndec'])
    if 'prev' in CTX: kw['prev'] = CTX['prev']
    kw.update(over)
    return tw.Twin(CTX['hz'], CTX['em'], CTX['start'], CTX['steps'], seed=seed, **kw)

def rollout(args):
    kind, theta, seed, over = args
    wd = world(seed, **over)
    o = tw.episode(wd, make_policy(kind, theta, seed), BUDGET if kind != 'NONE' else None)
    J = float(o.closures.sum() + OMEGA * o.unfilled.sum())
    return dict(policy=kind, seed=seed, J=J, closures=int(o.closures.sum()), unfilled=int(o.unfilled.sum()), stock=int(o.stock_after.iloc[-1]),
                supported=int(o.supported.sum()), vac_units=int(o.vac_units.sum()), extra=int(o.extra_entries.sum()), dense=int(o.closures_dense.sum()),
                shock=wd._shock, **{f'sup_{y}': int(a) + int(b) for y, a, b in zip(o.year, o.supported, o.vac_units)},
                **{f'v_{y}': int(b) for y, b in zip(o.year, o.vac_units)})

# ------------------------------------------------------------------ 진화 전략
def train(pool, theta0, iters=ITERS, pop=POP, sigma=0.35, lr=0.08, seed0=0, tag=''):
    th = np.array(theta0, float); m = np.zeros(NPAR); v = np.zeros(NPAR); hist = []
    rs = np.random.default_rng(12345 + seed0)
    for it in range(iters):
        eps = rs.normal(size=(pop, NPAR))
        if FIXPACE: eps[:, :2] = 0.0
        seeds = rs.integers(0, 10_000_000, pop)      # 학습 세계 시드(평가 세계 0~999와 겹치지 않음)
        seeds = seeds + 1_000_000
        jobs = [('RL', th + sigma * e, int(s), {}) for e, s in zip(eps, seeds)] + [('RL', th - sigma * e, int(s), {}) for e, s in zip(eps, seeds)]
        R = pool.map(rollout, jobs); f = -np.array([r['J'] for r in R], float)
        d = f[:pop] - f[pop:]                                                              # 같은 세계(공통 난수)에서 대칭 차이
        g = (d / (d.std() + 1e-8)) @ eps / (2 * pop)
        m = .9 * m + .1 * g; v = .999 * v + .001 * g ** 2; th = th + lr * (m / (1 - .9 ** (it + 1))) / (np.sqrt(v / (1 - .999 ** (it + 1))) + 1e-8)
        hist.append(dict(tag=tag, iter=it, mean_J=-f.mean(), **{f'th{i}': th[i] for i in range(NPAR)}))
        if it % 10 == 0 or it == iters - 1: print(f'  [{tag} ES {it:3d}] 평균 J {-f.mean():.1f}  θ = {np.round(th, 2)}', flush=True)
    return th, pd.DataFrame(hist)

def evaluate(pool, policies, seeds, over=None, label='base'):
    jobs = [(k, th, int(s), over or {}) for k, th in policies.items() for s in seeds]
    E = pd.DataFrame(pool.map(rollout, jobs)); E['world'] = label
    return E

def summarize(E, ref='RISK'):
    rows = []
    for (w, sh), g in list(E.groupby(['world', 'shock'])) + [((w, 'all'), g) for w, g in E.groupby('world')]:
        P = g.pivot(index='seed', columns='policy', values='J')
        for k in P.columns:
            gk = g[g.policy == k]; d0 = P[k] - P['NONE']; dr = P[k] - P[ref]
            rows.append(dict(world=w, shock=sh, n=len(P), policy=k, J=P[k].mean(), closures=gk.closures.mean(), unfilled=gk.unfilled.mean(), stock=gk.stock.mean(),
                             vac_share=gk.vac_units.sum() / max(gk.vac_units.sum() + gk.supported.sum(), 1),
                             dJ_none=d0.mean(), dJ_none_lo=d0.quantile(.05), dJ_none_hi=d0.quantile(.95),
                             dJ_ref=dr.mean(), dJ_ref_lo=dr.quantile(.05), dJ_ref_hi=dr.quantile(.95), win_ref=float((dr < 0).mean())))
    return pd.DataFrame(rows)

BASE = ['NONE', 'RANDOM', 'RISK', 'GREEDY', 'VAC', 'MIX_0.25', 'MIX_0.5', 'MIX_0.75']

if __name__ == '__main__':
    t0 = time.time(); pd.set_option('display.width', 250)
    with Pool(2, initializer=init) as pool:
        # 1) 열린 루프 고정 규칙 중 최선(학습 세계에서 선택)
        G = evaluate(pool, {k: None for k in BASE}, range(2_000_000, 2_000_000 + 150), label='train_grid')
        gj = G.groupby('policy').J.mean().sort_values(); best_static = gj.index[0]
        print('[고정 규칙, 학습 세계 150개] 평균 J'); print(gj.round(1).to_string()); print('  → 최선 고정 규칙:', best_static, flush=True)
        # 2) 강화학습(ES)
        theta0 = np.zeros(NPAR); theta0[5] = 1.0; theta0[12] = 1.0                 # R=위험 점수, V=예상 공실, V 비율 50%에서 출발
        th, H = train(pool, theta0, tag='target')
        H.to_csv(os.path.join(OUT, 'rl_train.csv'), index=False, encoding='utf-8-sig')
        json.dump({'theta': th.tolist(), 'names': ['pace0', 'pace_risk', 'v0', 'v_entry_short', 'v_unfilled', 'r_z_p', 'r_z_spill', 'r_z_logbiz', 'r_entrant', 'r_z_dong_clos',
                   'v_z_dong_rate', 'v_z_log_stock', 'v_z_exp_vac'], 'budget': BUDGET, 'omega': OMEGA, 'iters': ITERS, 'pop': POP, 'best_static': best_static},
                  open(os.path.join(OUT, 'rl_policy.json'), 'w'), ensure_ascii=False, indent=1)
        # 3) 평가: 학습에 쓰지 않은 세계 NEVAL개
        pol = {k: None for k in BASE}; pol['RL'] = th.tolist()
        E = evaluate(pool, pol, range(NEVAL))
    E.to_csv(os.path.join(OUT, 'rl_eval.csv'), index=False, encoding='utf-8-sig')
    Sm = summarize(E, ref=best_static); Sm['ref'] = best_static; Sm.to_csv(os.path.join(OUT, 'rl_summary.csv'), index=False, encoding='utf-8-sig')
    print(Sm.round(3).to_string(index=False))
    r = E[E.policy == 'RL']
    for sh, g in r.groupby('shock'): print(f'RL 연도별 V 단위 (충격 {sh}):', g[[c for c in E.columns if c.startswith('v_')]].mean().round(1).to_dict(), '총 지출', g[[c for c in E.columns if c.startswith('sup_')]].mean().round(1).to_dict())
    print(f'완료 {time.time() - t0:.0f}초')
