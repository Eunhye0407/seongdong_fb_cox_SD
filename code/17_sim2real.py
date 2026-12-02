"""17단계: Sim-to-Real 평가 — 트윈에서 학습한 정책을 현실에 옮겨도 되는가

현실에서 정책 효과(반사실)는 관측할 수 없으므로, 현실 격차(reality gap)를 네 갈래로 나눠 점검한다.
  (1) 센서 검증(실제 자료)  정책이 보는 p̂가 실제로 위험한 점포를 골라내는가.
      2024년 전이까지 학습한 위험식으로 2025-04-01 실제 점포의 p̂를 계산하고, 실제 1년 폐업률과 비교(보정도·상위 150곳 적중).
  (2) 시간 이전(temporal transfer)  2023년까지의 자료로 만든 '과거 트윈'(2023 출발)에서 학습한 정책을
      2026년 자료로 만든 '현재 트윈'에 재학습 없이 투입. 현재 트윈에서 직접 학습한 정책 대비 성과 비율 = 이전 효율.
      (과거 트윈 → 현재 트윈 사이의 계수·진입 변화가 '트윈 → 현실' 격차의 대리 지표)
  (3) 스트레스 세계(분포 밖)  학습 범위를 벗어난 조건: 2026형 진입 충격 상시, 집적 효과 약화(BIZ 계수 +2SE),
      지원 효과 약화(ψ = 0.9), 공실 매칭 효과 범위 밖(κ = 0.15, 0.60), 폐업 환경 악화(기저 위험 +0.2), 점포 고유 위험 최대(σ_u = 1.1)
      → 정책별 후회(regret) = 그 세계에서 가장 좋은 비교 정책 대비 손실
  (4) 결정 강건성  무작위 세계 300개에서 RL이 최선 고정 규칙·RISK보다 나은 비율, 가정(ψ, κ, σ_u) 구간별로

입력  15·16단계 모듈, outputs/twin_rl/rl_policy.json
출력  outputs/twin_rl/s2r_sensor.csv, s2r_transfer.csv, s2r_stress.csv, s2r_robust.csv
실행  python code/17_sim2real.py         (2코어 약 20분)
"""
import os, sys, json, time, importlib.util, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_s = importlib.util.spec_from_file_location('rl', os.path.join(W, 'code', '16_rl_policy.py')); rl = importlib.util.module_from_spec(_s); sys.modules['rl'] = rl; _s.loader.exec_module(rl)
tw = rl.tw; sys.modules['tw'] = tw; OUT = tw.OUT
POL = json.load(open(os.path.join(OUT, 'rl_policy.json'))); TH = POL['theta']; BEST = POL['best_static']
NS = int(os.environ.get('NS', 200)); SRC_ITERS = int(os.environ.get('SRC_ITERS', 100))
PANEL = tw.fb.PANEL.groupby('year')[['E', 'D']].sum()

def init_src(): rl.init(dict(hz_years=[2021, 2022], em_year=2023, start=2023, steps=[2024, 2025, 2026, 2027, 2028, 2029], ndec=4)); rl.CTX['prev'] = (int(PANEL.E[2023]), int(PANEL.D[2023]))
def init_tgt(): rl.init(); rl.CTX['prev'] = (int(PANEL.E[2026]), int(PANEL.D[2026]))

def rollout_p(args):
    kind, theta, seed, over = args
    r = rl.rollout(args); wd = rl.world(seed, **over)
    r.update(psi=wd.psi, kappa=wd.kappa, sigma_u=wd.sigma_u); return r

def sensor():
    """(1) 실제 2025 코호트: 2024년 전이까지 학습한 트윈 위험식의 p̂ vs 실제 1년 폐업"""
    from sklearn.metrics import roc_auc_score
    hz = tw.fit_hazard([2021, 2022, 2023, 2024]); st = tw.state_from(tw.CO[2025]); C, B, _, _ = tw.counts(st)
    p = 1 - np.exp(-np.exp(tw.lin(hz['beta'], st, C, B))); y = tw.CO[2025].ev.values
    d = pd.DataFrame({'p': p, 'y': y}); d['decile'] = pd.qcut(d.p.rank(method='first'), 10, labels=range(1, 11))
    T = d.groupby('decile').agg(n=('y', 'size'), pred=('p', 'mean'), actual=('y', 'mean')).reset_index()
    top = np.argsort(-p)[:150]; rnd = y.mean()
    extra = dict(auc=roc_auc_score(y, p), top150_actual=y[top].mean(), all_actual=rnd, top150_pred=p[top].mean(), all_pred=p.mean(),
                 lift=y[top].mean() / rnd, n=len(y), events=int(y.sum()))
    return T, extra

STRESS = {
    'S1 진입 충격 상시(−0.3)': dict(shock=(0, -0.30)),
    'S2 집적 효과 약화(BIZ +2SE)': 'biz',
    'S3 지원 효과 약화(ψ=0.9)': dict(psi=0.90),
    'S4 공실 매칭 약함(κ=0.15, 범위 밖)': dict(kappa=0.15),
    'S5 공실 매칭 강함(κ=0.60, 범위 밖)': dict(kappa=0.60),
    'S6 폐업 환경 악화(기저 +0.2)': 'const',
    'S7 점포 고유 위험 최대(σu=1.1)': dict(sigma_u=1.1),
    'S8 진입 충격 없음': dict(shock=None),
    'S9 위험 점수 과신 없음(s=1, 보정 전 트윈)': dict(calib_s=1.0),
    'S10 위험 점수 과신 심함(s=0.45)': dict(calib_s=0.45),
}

if __name__ == '__main__':
    t0 = time.time(); pd.set_option('display.width', 250)
    # ---- (1) 센서
    T, ex = sensor(); T.to_csv(os.path.join(OUT, 's2r_sensor.csv'), index=False, encoding='utf-8-sig')
    print('[센서 검증, 실제 2025-04 코호트 n=%d, 폐업 %d]' % (ex['n'], ex['events'])); print(T.round(3).to_string(index=False))
    print({k: round(v, 3) for k, v in ex.items()})
    json.dump(ex, open(os.path.join(OUT, 's2r_sensor_summary.json'), 'w'), indent=1)
    kinds = ['NONE', 'RISK', 'GREEDY', 'VAC', 'MIX_0.25', 'MIX_0.5', 'MIX_0.75']
    hz = tw.fit_hazard(tw.sd.YEARS); bi = hz['names'].index('BIZ200'); ci = hz['names'].index('const')
    trp = os.path.join(OUT, 's2r_transfer_runs.csv')
    if os.environ.get('REUSE_TRANSFER') == '1' and os.path.exists(trp):      # 시간 이전 결과 재사용(스트레스·강건성만 다시)
        TR = pd.read_csv(trp); Et = TR[TR.world == 'target'].copy()
    else:
        # ---- (2) 시간 이전: 과거 트윈에서 학습
        with Pool(2, initializer=init_src) as pool:
            th0 = np.zeros(rl.NPAR); th0[5] = 1.0; th0[12] = 1.0
            th_src, Hs = rl.train(pool, th0, iters=SRC_ITERS, pop=rl.POP, tag='source(2023)')
            json.dump({'theta_src': th_src.tolist()}, open(os.path.join(OUT, 's2r_theta_src.json'), 'w'))
            Es = rl.evaluate(pool, {k: None for k in kinds} | {'RL': th_src.tolist()}, range(3_000_000, 3_000_000 + NS), label='source')
        with Pool(2, initializer=init_tgt) as pool:
            jobs = [(k, th, int(s), {}) for k, th in ({k: None for k in kinds} | {'RL_tgt': TH, 'RL_src': th_src.tolist()}).items() for s in range(NS)]
            Et = pd.DataFrame(pool.map(rollout_p, [(k.split('_')[0] if k.startswith('RL') else k, th, s, o) for k, th, s, o in jobs]))
            Et['policy'] = [k for k, _, _, _ in jobs]; Et['world'] = 'target'
        Es['policy'] = Es.policy.where(Es.policy != 'RL', 'RL_src')
        TR = pd.concat([Es, Et]); TR.to_csv(trp, index=False, encoding='utf-8-sig')
    rows = []
    for w, g in TR.groupby('world'):
        P = g.pivot(index='seed', columns='policy', values='J')
        for k in P.columns:
            d = P[k] - P['NONE']; rows.append(dict(world=w, policy=k, J=P[k].mean(), gain=-d.mean(), gain_lo=-d.quantile(.95), gain_hi=-d.quantile(.05)))
    TS = pd.DataFrame(rows)
    gt = TS[(TS.world == 'target')].set_index('policy').gain
    TS['transfer_ratio'] = np.where(TS.world == 'target', TS.gain / gt.get('RL_tgt', np.nan), np.nan)
    TS.to_csv(os.path.join(OUT, 's2r_transfer.csv'), index=False, encoding='utf-8-sig')
    print('[시간 이전] gain = NONE 대비 J 감소'); print(TS.round(2).to_string(index=False), flush=True)
    # ---- (3) 스트레스
    SR = []
    with Pool(2, initializer=init_tgt) as pool:
        for name, ov in STRESS.items():
            if ov == 'biz': ov = dict(beta_override={'BIZ200': hz['beta'][bi] + 2 * hz['se'][bi]})
            elif ov == 'const': ov = dict(beta_override={'const': hz['beta'][ci] + 0.2})
            jj = [(k, th, int(s), ov) for k, th in ({k: None for k in kinds} | {'RL': TH}).items() for s in range(NS // 2)]
            e = pd.DataFrame(pool.map(rl.rollout, jj)); e['world'] = name; SR.append(e)
    S = pd.concat(SR); S.to_csv(os.path.join(OUT, 's2r_stress_runs.csv'), index=False, encoding='utf-8-sig')
    # 스트레스 요약
    rows = []
    for w, g in S.groupby('world', sort=False):
        P = g.pivot(index='seed', columns='policy', values='J'); m = P.mean(); best = m.drop('NONE').min()
        for k in P.columns:
            rows.append(dict(world=w, policy=k, J=m[k], gain=m['NONE'] - m[k], regret=m[k] - best, rank=int((m.drop('NONE') < m[k]).sum()) + 1 if k != 'NONE' else np.nan,
                             win_vs_best_static=float(((P[k] - P[BEST]) < 0).mean()) if k == 'RL' else np.nan))
    ST = pd.DataFrame(rows); ST.to_csv(os.path.join(OUT, 's2r_stress.csv'), index=False, encoding='utf-8-sig')
    print('[스트레스 세계] regret = 그 세계 최선 정책 대비 J 손실'); print(ST.pivot(index='world', columns='policy', values='regret').round(1).to_string())
    # ---- (4) 결정 강건성: 현재 트윈 평가 세계를 가정 구간별로
    g = Et.copy(); P = g.pivot(index='seed', columns='policy', values='J'); prm = g[g.policy == 'NONE'].set_index('seed')[['psi', 'kappa', 'sigma_u', 'shock']]
    if BEST not in P: P[BEST] = P['RISK']        # 재사용한 시간 이전 결과에 GREEDY가 없으면 RISK(16단계에서 GREEDY와 차이 0.2)로 대신
    D = prm.assign(rl_vs_best=P['RL_tgt'] - P[BEST], rl_vs_risk=P['RL_tgt'] - P['RISK'], rl_vs_vac=P['RL_tgt'] - P['VAC'])
    rows = []
    for col, bins in (('psi', [0.6, 0.68, 0.77, 0.85]), ('kappa', [0.2, 0.3, 0.4, 0.5]), ('sigma_u', [0, 0.37, 0.73, 1.1])):
        for iv, h in D.groupby(pd.cut(D[col], bins, include_lowest=True)):
            rows.append(dict(param=col, bin=str(iv), n=len(h), win_vs_best=float((h.rl_vs_best < 0).mean()), mean_vs_best=h.rl_vs_best.mean(),
                             win_vs_risk=float((h.rl_vs_risk < 0).mean()), win_vs_vac=float((h.rl_vs_vac < 0).mean())))
    for sh, h in D.groupby('shock'):
        rows.append(dict(param='shock', bin=sh, n=len(h), win_vs_best=float((h.rl_vs_best < 0).mean()), mean_vs_best=h.rl_vs_best.mean(),
                         win_vs_risk=float((h.rl_vs_risk < 0).mean()), win_vs_vac=float((h.rl_vs_vac < 0).mean())))
    rows.append(dict(param='전체', bin='', n=len(D), win_vs_best=float((D.rl_vs_best < 0).mean()), mean_vs_best=D.rl_vs_best.mean(),
                     win_vs_risk=float((D.rl_vs_risk < 0).mean()), win_vs_vac=float((D.rl_vs_vac < 0).mean())))
    RB = pd.DataFrame(rows); RB.to_csv(os.path.join(OUT, 's2r_robust.csv'), index=False, encoding='utf-8-sig')
    print(f'[결정 강건성] 최선 고정 규칙 = {BEST}'); print(RB.round(3).to_string(index=False))
    print(f'완료 {time.time() - t0:.0f}초')
