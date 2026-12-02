"""15단계: 성동구 음식점 디지털 트윈 — 12단계 Cox–SD 결합 모형을 점포 단위로 벡터화하고, 실제 자료와 동기화·동화하는 층을 더함

왜 다시 만드나
  12단계 run()은 pandas 기반이라 4년 예측 1회에 수 초가 걸린다. 강화학습(16단계)과 Sim-to-Real 평가(17단계)는
  수천~수만 회의 에피소드가 필요하므로 같은 식을 numpy로 다시 쓰고, 12단계와 같은 결과를 내는지 확인한다(check).

트윈의 구성 (모형 → 트윈으로 바뀌는 부분)
  (1) 상태 동기화   매 기준일(4월 1일) 실제 영업 점포(인허가 원자료)로 상태를 덮어쓴다. 2026-04-01 실제 3,947곳에서 출발.
  (2) 위험식        점포-연 cloglog. 12단계 식에 동 고정효과(13단계에서 동별 폐업률 상관 0.57 → 0.97)와 연도 고정효과를 더해,
                    연도 효과의 표준편차를 '해마다 바뀌는 폐업 환경(드리프트)'의 크기로 쓴다.
                    η_it = a + δ_t + θ'Z_i + β_C·C200_it/10 + β_B·BIZ200_it/10 + γ_dong(i) + u_i
  (3) 관측 잡음     u_i ~ N(0, σ_u²)는 자료에 없는 점포 고유 위험(경영 능력·건물 상태 등). 정책은 u_i를 모른 채 p̂(u=0)만 본다.
                    σ_u는 트윈 안에서 p̂의 시간 밖 AUC가 실제 관측치(0.56~0.62, 13단계)와 같아지도록 보정한다.
  (4) 진입식        12단계와 같음(동·연도 FE Poisson, 공실 재진입 탄력성 b, 연도 충격 ε).
  (2') 위험식 개선(v2)  개업 1년 차 더미 추가. 시간 밖 검증(2021–22→2023, →2024, →2025)에서 AUC 0.571/0.591/0.604 → 0.581/0.600/0.608,
                    AIC 13,669 → 13,634. ln(1+BIZ)·BIZ² 비선형은 개선 없음(선형 유지). 공실 이월(전년 미충원 공실 → 진입)은 진입식에서 p = .75로 기각.
  (3') 현실 격차 보정(v3)  시간 밖 실제 자료에서 모형 위험 점수는 과신한다(17단계 s2r_sensor_folds.csv):
                    보정 기울기 0.626/0.758/0.761(2023/24/25 평가), 상위 150곳 리프트 1.87/1.44/1.13(3개 구간 평균 1.48,
                    상위 150곳의 폐업은 구간당 20곳 안팎이라 흔들림이 큼), 상위 400곳 리프트 1.38/1.54/1.38(평균 1.43), AUC 0.579/0.601/0.608.
                    보정 전 트윈(s = 1)은 상위 150곳 리프트가 약 1.9로 실측보다 크다. 그래서 트윈의 '참' 위험은 선형예측의 편차를
                    s배로 줄이고 정책은 줄이지 않은 p̂를 본다. s ~ U(0.55, 0.80)은 트윈 안 같은 지표(17단계 s2r_sensor_twin.csv)가
                    실측 3개 구간 평균(리프트 150·400, AUC)과 맞는 범위다. 2025년 한 구간(1.13)처럼 더 약한 경우는 17단계 스트레스 S10(s = 0.45)으로 본다.
  (5) 나우캐스팅    연중(4~9월) 인허가 건수로 그해 진입 수준 τ를 갱신한다. 상반기 건수/연간 비율은 2017~2026년 0.45~0.58로 안정적.

입력  data/yearly/cohort_*.csv(6단계), data/raw/성동구_일반음식점_인허가_갱신_20261019.csv, 12단계 모듈
출력  outputs/twin_rl/twin_params.csv      위험식 계수(동·연도 FE)
      outputs/twin_rl/twin_check.csv       12단계 run()과 트윈의 2027~2030 S0 비교
      outputs/twin_rl/twin_sync.csv        동기화(1년 앞) vs 개방 루프 예측 오차, 나우캐스팅 효과
      outputs/twin_rl/twin_calib.csv       σ_u 보정 곡선(트윈 AUC)
실행  python code/15_digital_twin.py        (2코어 약 30초)
"""
import os, sys, importlib.util, warnings, time
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.spatial import cKDTree
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(W, 'outputs', 'twin_rl'); os.makedirs(OUT, exist_ok=True)
_s = importlib.util.spec_from_file_location('fb', os.path.join(W, 'code', '12_sd_feedback_model.py')); fb = importlib.util.module_from_spec(_s); _s.loader.exec_module(fb)
sd, pai = fb.sd, fb.pai
fb.build_2026()
CO = sd.CO; DONGS = fb.DONGS; DIX = {k: i for i, k in enumerate(DONGS)}
CATS = ['한식음식점'] + sd.CATS; CIX = {c: i for i, c in enumerate(CATS)}
CODES = sorted(set().union(*[set(d.code) for d in CO.values()])); KIX = {c: i for i, c in enumerate(CODES)}
RAD = 200.0
AGE1 = os.environ.get('AGE1', '1') == '1'      # 개업 1년 차 더미(v2): 시간 밖 AUC 3개 구간 모두 개선(0.589→0.596), BIZ 비선형은 개선 없음
ENT_UID = 50_000; UMAX = ENT_UID + 8 * 20000      # 기존 점포 uid < 50,000, 신규 점포 uid = 연도·동·순번으로 고정

# ------------------------------------------------------------------ 상태(점포 배열)
def state_from(d):
    """코호트 DataFrame → 트윈 상태(dict of arrays)"""
    a = pai.attrs(d)
    return dict(x=a.x.values.astype(float), y=a.y.values.astype(float), code=a.code.map(KIX).values.astype(int),
                cat=a.cat.map(CIX).values.astype(int), age=a.age.values.astype(float), mid=a.mid.values.astype(float),
                high=a.high.values.astype(float), dong=a.dong.map(DIX).fillna(0).values.astype(int), ent=np.zeros(len(a), int))

def neighbors(st):
    """반경 200m 이웃 쌍(i<j, 같은 건물 포함)"""
    P = np.c_[st['x'], st['y']]
    pr = cKDTree(P).query_pairs(RAD, output_type='ndarray')
    return pr[:, 0], pr[:, 1]

def counts(st, I=None, J=None):
    if I is None: I, J = neighbors(st)
    n = len(st['x']); biz = np.bincount(I, minlength=n) + np.bincount(J, minlength=n)
    same = st['code'][I] == st['code'][J]
    c = np.bincount(I[same], minlength=n) + np.bincount(J[same], minlength=n)
    return c, biz, I, J

# ------------------------------------------------------------------ 위험식 (동·연도 FE cloglog)
def design(st, C, B, year_idx=None, nyear=0):
    n = len(st['x']); cols = [np.ones(n), np.log1p(st['age'])]
    names = ['const', 'log_age']
    if AGE1: cols.append((st['age'] < 1).astype(float)); names.append('age_lt1')
    for k in range(1, len(CATS)): cols.append((st['cat'] == k).astype(float)); names.append('c_' + CATS[k])
    cols += [C / 10.0, B / 10.0]; names += ['C200', 'BIZ200']
    for k in range(1, len(DONGS)): cols.append((st['dong'] == k).astype(float)); names.append('d_' + DONGS[k])
    if nyear:
        for t in range(1, nyear): cols.append((year_idx == t).astype(float)); names.append(f'y{t}')
    return np.column_stack(cols), names

def fit_hazard(years):
    """점포-연 cloglog, 동·연도 FE, 점포 군집 SE. 반환: 계수(연도 FE 제외)·공분산·연도 효과·이름"""
    Xs, ys, gs = [], [], []
    for t, Y in enumerate(years):
        st = state_from(CO[Y]); C, B, _, _ = counts(st)
        Xt, names = design(st, C, B, np.full(len(C), t), len(years)); Xs.append(Xt)
        ys.append(CO[Y].ev.values); gs.append(CO[Y].restaurant_id.values)
    X = np.vstack(Xs)
    y = np.concatenate(ys); g = pd.factorize(np.concatenate(gs))[0]
    keep = [i for i in range(X.shape[1]) if X[:, i].std() > 0 or i == 0]
    m = sm.GLM(y, X[:, keep], family=sm.families.Binomial(link=sm.families.links.CLogLog())).fit(cov_type='cluster', cov_kwds={'groups': g})
    full = np.zeros(X.shape[1]); full[keep] = m.params
    cov = np.zeros((X.shape[1], X.shape[1])); cov[np.ix_(keep, keep)] = m.cov_params()
    ny = len(years) - 1; base = len(names) - ny
    yfe = np.r_[0.0, full[base:]] if ny else np.zeros(1)
    beta = full[:base].copy(); beta[0] += yfe.mean()          # 미래 연도 = 연도 효과 평균
    se = np.sqrt(np.diag(cov))
    return dict(beta=beta, cov=cov[:base, :base], names=names[:base], yfe=yfe, drift_sd=float(np.std(yfe, ddof=1)) if ny > 1 else 0.10,
                se=se[:base], n=len(y), events=int(y.sum()), years=list(years))

def lin(beta, st, C, B):
    X, _ = design(st, C, B); return X @ beta

# ------------------------------------------------------------------ 진입 원형(업종·입지 표본)
def tpl_pool(start):
    _, T = fb.templates(start)
    T = T.assign(code_i=T.code.map(KIX), cat_i=T.cat.map(CIX), dong_i=T.dong.map(DIX)).dropna(subset=['dong_i'])
    pools = {}
    for k in range(len(DONGS)):
        g = T[T.dong_i == k]
        if len(g) == 0: g = T
        pools[k] = {c: g[s].values.astype(float if c in 'xy' or c in ('mid', 'high') else int) for c, s in
                    (('x', 'x'), ('y', 'y'), ('code', 'code_i'), ('cat', 'cat_i'), ('mid', 'mid'), ('high', 'high'))}
    return pools

# ------------------------------------------------------------------ 월별 인허가 → 진입 나우캐스팅
_L = fb.read_license(); _L = _L[_L.dong.isin(DONGS)]
def half_year_licenses(Y):
    a, m6 = pd.Timestamp(f'{Y - 1}-04-01'), pd.Timestamp(f'{Y - 1}-10-01')
    return int(((_L.open > a) & (_L.open <= m6)).sum())
def nowcast_entries(Y, w=5):
    """Y년 4월 기준 진입 수(동 패널 E 합계)를 전년 4~9월 인허가 건수로 예측. 비율은 직전 w개 연도에서만 학습"""
    P = fb.PANEL.groupby('year').E.sum()
    r = np.mean([P[y] / half_year_licenses(y) for y in range(Y - w, Y)])
    return half_year_licenses(Y) * r

# ------------------------------------------------------------------ 시뮬레이터
class Twin:
    """한 '세계'(계수·드리프트·잡음 한 벌)에서 start 기준일부터 steps 동안 진행. policy(obs) → 지원 점포 인덱스"""
    def __init__(self, hz, em, start, steps, seed, sigma_u=0.0, psi=0.75, randomize=True, entry='endo',
                 tau_shift=0.0, beta_override=None, drift=True, nowcast=None, bmult=1.0, kappa=0.35, shock=None, prev=(411, 473), n_dec=None, calib_s=1.0):
        self.rng = np.random.default_rng(seed); r = self.rng
        self.hz, self.em, self.steps, self.entry = hz, em, list(steps), entry
        self.beta_hat = hz['beta']                                                    # 정책이 보는 모형(점추정)
        self.beta = r.multivariate_normal(hz['beta'], hz['cov']) if randomize else hz['beta'].copy()
        if beta_override:
            for k, v in beta_override.items(): self.beta[hz['names'].index(k)] = v
        self.delta = r.normal(0, hz['drift_sd'], len(steps)) if (randomize and drift) else np.zeros(len(steps))
        self.b = (r.normal(em['b'], em['bse']) if randomize else em['b']) * bmult
        self.eps = (r.normal(0, em['sig'], len(steps)) if randomize else np.zeros(len(steps))) + tau_shift
        self.nowcast = nowcast or {}
        self._shock = 'none' if shock is None else 'shock'
        if shock is not None:                                   # (시작 연도 인덱스, 크기): 그해부터 진입 수준이 계속 낮아짐(2026형 진입 충격)
            self.eps[shock[0]:] += shock[1]
        self.kappa = kappa
        self.calib_s = calib_s                               # 현실 격차 보정: 실제 위험 = 평균 + s·(모형 선형예측 − 평균). 실측 시간 밖 보정 기울기 0.63~0.76
        self.n_dec = n_dec or len(steps)                     # 정책이 결정하는 해 수(이후는 정책 없이 진행해 '미룬 폐업'까지 집계)
        self.sigma_u, self.psi = sigma_u, psi
        self.st = state_from(CO[start]); n = len(self.st['x'])
        self.st['u'] = r.normal(0, sigma_u, n) - sigma_u ** 2 / 2            # 평균 위험 보존(로그정규 평균 보정)
        self.st['uid'] = np.arange(n); self.nid = n
        self.U = np.random.default_rng(seed + 777).random((UMAX, len(steps)))   # 폐업 공통 난수(점포 고유 ID × 연도)
        self.seed = seed
        self.pools = tpl_pool(start); self.t = 0
        self.ac = np.array([em['a'][k] for k in DONGS]); self.cc = np.array([em['c'][k] for k in DONGS])
        self.log = []; self.last = dict(clos_rate=np.zeros(len(DONGS)), E=prev[0], D=prev[1], unfilled=max(prev[1] - prev[0], 0))

    def observe(self):
        """정책이 관측하는 정보: 점포별 예상 폐업확률 p̂(점추정 계수, u 없음), 이웃 파급 spill̂, 밀도, 동 정보"""
        st = self.st; C, B, I, J = counts(st); self._cache = (C, B, I, J)
        eta = lin(self.beta_hat, st, C, B); p = 1 - np.exp(-np.exp(eta))
        dp = (1 - p) * np.exp(eta) * abs(self.beta_hat[self.hz['names'].index('BIZ200')]) / 10   # 이웃 1곳 감소 시 p 증가분
        spill = np.bincount(I, weights=dp[J], minlength=len(p)) + np.bincount(J, weights=dp[I], minlength=len(p))
        return dict(p=p, spill=spill, biz=B, ent=st['ent'], age=st['age'], dong=st['dong'], t=self.t, T=self.n_dec,
                    n=len(p), dong_clos=self.last['clos_rate'][st['dong']], dong_rate=self.last['clos_rate'],
                    stock_dong=np.bincount(st['dong'], minlength=len(DONGS)),
                    e_ratio=self.last['E'] / max(self.last['D'], 1), unfilled_prev=self.last['unfilled'])

    def step(self, support=None, vac_units=None):
        st, t = self.st, self.t
        C, B, I, J = self._cache if hasattr(self, '_cache') else counts(st)
        e0 = lin(self.beta, st, C, B)
        if self.calib_s != 1.0: e0 = e0.mean() + self.calib_s * (e0 - e0.mean())
        eta = e0 + self.delta[t] + st['u']
        h = np.exp(eta)
        sup = np.zeros(len(h), bool)
        if support is not None and len(support): sup[support] = True; h[sup] *= self.psi
        p = 1 - np.exp(-h)
        closed = self.U[st['uid'], t] < p
        n_d = len(DONGS); Dk = np.bincount(st['dong'][closed], minlength=n_d); Sk = np.bincount(st['dong'], minlength=n_d)
        rec = dict(year=self.steps[t], stock_before=len(p), closures=int(closed.sum()), supported=int(sup.sum()),
                   saved_exp=float((1 - np.exp(-h[sup] / self.psi) - p[sup]).sum()) if sup.any() else 0.0,
                   closures_dense=int((closed & (B >= pai.BIZ_HI)).sum()))
        vac = {k: list(np.flatnonzero(closed & (st['dong'] == k))) for k in range(n_d)}
        keep = ~closed
        new = {c: v[keep] for c, v in st.items()}; new['age'] = new['age'] + 1; new['ent'] = np.where(new['ent'] == 1, 2, 0)
        # 진입
        parts = []; filled = np.zeros(n_d, int); extra = np.zeros(n_d, int)
        if self.entry == 'endo':
            mu = np.exp(self.ac + self.b * (np.log(Dk + 1) - self.cc) + self.eps[t])
            Y = self.steps[t]
            if Y in self.nowcast:                       # 나우캐스팅: 연중 인허가로 그해 진입 총량을 맞춤
                mu = mu * self.nowcast[Y] / mu.sum()
            for k in range(n_d):
                rk = np.random.default_rng([self.seed, 31, t, k])      # 연도·동별 독립 스트림: 정책이 바뀌어도 다른 동·연도 난수는 그대로
                n = min(int(rk.poisson(mu[k])), 499)
                if n == 0: continue
                pool = self.pools[k]; ix = rk.integers(0, len(pool['x']), n)
                Z = {c: pool[c][ix].copy() for c in pool}; Z['dong'] = np.full(n, k)
                vk = np.array(vac[k], int); vk = vk[rk.permutation(len(vk))]; m = min(n, len(vk))
                if m:
                    for c in ('x', 'y', 'mid', 'high'): Z[c][:m] = st[c][vk[:m]]
                Z['age'] = rk.random(n); Z['u'] = rk.normal(0, self.sigma_u, n) - self.sigma_u ** 2 / 2
                Z['uid'] = ENT_UID + t * 20000 + k * 1000 + np.arange(n)
                parts.append(Z); filled[k] += m
        else:                                            # 외생 진입: 실제 신규 점포
            Yn = self.steps[t]; d = CO[Yn][~CO[Yn].restaurant_id.isin(set(CO[Yn - 1].restaurant_id))]
            e = state_from(d); ne_ = len(e['x']); rk = np.random.default_rng([self.seed, 32, t])
            Z = {c: e[c] for c in ('x', 'y', 'code', 'cat', 'mid', 'high', 'dong')}
            Z['age'] = rk.random(ne_); Z['u'] = rk.normal(0, self.sigma_u, ne_) - self.sigma_u ** 2 / 2; Z['uid'] = ENT_UID + t * 20000 + np.arange(ne_)
            parts.append(Z)
        if vac_units is not None and self.entry == 'endo':      # 공실 재입점 매칭: 동 k에 배정한 단위마다 확률 κ로 남은 공실에 신규 점포 1곳
            for k in range(n_d):
                u_ = int(vac_units[k]); free = len(vac[k]) - filled[k]
                if u_ <= 0 or free <= 0: continue
                rk = np.random.default_rng([self.seed, 33, t, k]); n = min(int(rk.binomial(u_, self.kappa)), free)
                if n == 0: continue
                vk = np.array(vac[k], int); vk = vk[np.random.default_rng([self.seed, 31, t, k]).permutation(len(vk))][filled[k]:filled[k] + n]
                pool = self.pools[k]; ix = rk.integers(0, len(pool['x']), n)
                Z = {c: pool[c][ix].copy() for c in pool}; Z['dong'] = np.full(n, k)
                for c in ('x', 'y', 'mid', 'high'): Z[c] = st[c][vk]
                Z['age'] = rk.random(n); Z['u'] = rk.normal(0, self.sigma_u, n) - self.sigma_u ** 2 / 2
                Z['uid'] = ENT_UID + t * 20000 + k * 1000 + 500 + np.arange(n)
                parts.append(Z); extra[k] = n
        if parts:
            E = {c: np.concatenate([p_[c] for p_ in parts]) for c in parts[0]}; ne = len(E['x'])
            E['ent'] = np.ones(ne, int)
            new = {c: np.concatenate([new[c], E[c].astype(new[c].dtype)]) for c in new}
        else: ne = 0
        fil = int(filled.sum() + extra.sum())
        rec.update(entries=ne, extra_entries=int(extra.sum()), vac_units=int(np.sum(vac_units)) if vac_units is not None else 0,
                   filled=fil, unfilled=int(closed.sum()) - fil, stock_after=len(new['x']))
        self.last = dict(clos_rate=Dk / np.maximum(Sk, 1), E=ne, D=int(closed.sum()), unfilled=int(closed.sum()) - fil)
        self.st = new; self.t += 1
        if hasattr(self, '_cache'): del self._cache
        self.log.append(rec)
        return rec, closed

    def done(self): return self.t >= len(self.steps)

def episode(tw, policy=None, budget=None):
    """policy(obs, remaining_budget) → 지원 점포 인덱스. 반환: 연도별 기록 DataFrame"""
    rem = budget
    while not tw.done():
        obs = tw.observe(); sup, vu = None, None
        if policy is not None and tw.t < tw.n_dec:
            a = policy(obs, rem)
            sup, vu = a if isinstance(a, tuple) else (a, None)
            rem = rem - len(sup) - (int(np.sum(vu)) if vu is not None else 0) if rem is not None else None
        tw.step(sup, vu)
    return pd.DataFrame(tw.log)

# ------------------------------------------------------------------ 보정: σ_u ↔ 트윈 시간 밖 AUC
def twin_auc(hz, em, sigma_u, reps=6):
    """2021 코호트 상태에서 1년. 정책 관점 p̂(u 없음, 점추정)로 시뮬레이션된 폐업을 맞히는 AUC"""
    from sklearn.metrics import roc_auc_score
    a = []
    for r in range(reps):
        tw = Twin(hz, em, 2021, [2022], seed=500 + r, sigma_u=sigma_u, entry='exo')
        obs = tw.observe(); _, closed = tw.step(None); a.append(roc_auc_score(closed, obs['p']))
    return float(np.mean(a))

def real_auc(hz_years, test_year):
    """실제 자료의 시간 밖 AUC: hz_years 전이로 학습한 트윈 위험식(u 없음)이 test_year 코호트의 실제 1년 폐업을 맞히는 정도"""
    from sklearn.metrics import roc_auc_score
    hz = fit_hazard(hz_years); st = state_from(CO[test_year]); C, B, _, _ = counts(st)
    return float(roc_auc_score(CO[test_year].ev.values, lin(hz['beta'], st, C, B)))

if __name__ == '__main__':
    t0 = time.time()
    # ---- 1) 위험식
    HZ = fit_hazard(sd.YEARS); EM = fb.entry_model(2026)
    nm = HZ['names']; ib, ic = nm.index('BIZ200'), nm.index('C200')
    print(f"[위험식 동·연도 FE] 점포-연 {HZ['n']}건, 폐업 {HZ['events']}건 | BIZ200 10곳당 HR {np.exp(HZ['beta'][ib]):.3f} (SE {HZ['se'][ib]:.3f}), "
          f"C200 HR {np.exp(HZ['beta'][ic]):.3f} (SE {HZ['se'][ic]:.3f}) | 연도 효과 {np.round(HZ['yfe'], 3)} → 드리프트 SD {HZ['drift_sd']:.3f}")
    pd.DataFrame({'name': nm, 'coef': HZ['beta'], 'se': HZ['se'], 'hr': np.exp(HZ['beta'])}).to_csv(os.path.join(OUT, 'twin_params.csv'), index=False, encoding='utf-8-sig')

    # ---- 2) 12단계와 일치 확인: 동 FE·드리프트 없이 12단계 계수로 S0 2027~2030
    m8 = sd.fit(sd.YEARS); rows = []
    for r in range(30):
        beta, keep = fb.draw_beta(m8, np.random.default_rng(r)); o, _ = fb.run(2026, [2027, 2028, 2029, 2030], beta, keep, EM, r, entry='endo')
        rows.append(dict(model='12단계 run()', rep=r, closures=o.closures.sum(), stock=o.stock_after.iloc[-1]))
    tt = time.time()
    for r in range(30):
        o = episode(Twin(HZ, EM, 2026, [2027, 2028, 2029, 2030], seed=r, sigma_u=0.0, drift=False))
        rows.append(dict(model='트윈(동 FE, 드리프트 없음)', rep=r, closures=o.closures.sum(), stock=o.stock_after.iloc[-1]))
    ep_sec = (time.time() - tt) / 30
    CK = pd.DataFrame(rows); CK.to_csv(os.path.join(OUT, 'twin_check.csv'), index=False, encoding='utf-8-sig')
    print('[일치 확인] 2027~2030 S0 (30회)'); print(CK.groupby('model')[['closures', 'stock']].agg(['mean', 'std']).round(1).to_string())
    print(f'  트윈 에피소드 1회 {ep_sec:.2f}초')

    # ---- 3) σ_u 보정: 실제 시간 밖 AUC vs 트윈 AUC
    ra = {f'{ys[0]}–{ys[-1]}→{ty}': real_auc(ys, ty) for ys, ty in (([2021, 2022], 2023), ([2021, 2022, 2023], 2024), ([2021, 2022, 2023, 2024], 2025))}
    print('[실제 시간 밖 AUC, 트윈 위험식]', {k: round(v, 3) for k, v in ra.items()})
    target = float(np.mean(list(ra.values())))
    cal = [dict(sigma_u=s, twin_auc=twin_auc(HZ, EM, s)) for s in (0.0, 0.3, 0.5, 0.7, 0.9, 1.1)]
    CAL = pd.DataFrame(cal); CAL['target_real_auc'] = target; CAL.to_csv(os.path.join(OUT, 'twin_calib.csv'), index=False, encoding='utf-8-sig')
    print(CAL.round(3).to_string(index=False))
    print(f'[보정] 실제 평균 AUC {target:.3f}')

    # ---- 4) 동기화 검증: 1년 앞(매년 실제 상태로 동기화, 그 시점까지 자료로만 학습) vs 개방 루프(2021 출발), 나우캐스팅
    act = {Y: len(CO[Y]) for Y in list(sd.YEARS) + [2026]}
    actE = {Y: int(len(CO[Y]) - (CO[Y - 1].ev == 0).sum()) for Y in range(2022, 2027)}
    rows = []
    for Y in range(2023, 2027):
        hz = fit_hazard([y for y in sd.YEARS if y <= Y - 2]); em = fb.entry_model(Y - 1)     # Y-1 기준일 시점에 알 수 있는 자료만
        nc = nowcast_entries(Y)
        for mode in ('동기화', '동기화+나우캐스팅'):
            sims = [episode(Twin(hz, em, Y - 1, [Y], seed=r, sigma_u=0.0, nowcast={Y: nc} if mode != '동기화' else None)) for r in range(40)]
            s = np.array([o.stock_after.iloc[-1] for o in sims]); e = np.array([o.entries.iloc[-1] for o in sims]); c = np.array([o.closures.iloc[-1] for o in sims])
            rows.append(dict(year=Y, mode=mode, stock_sim=s.mean(), lo=np.quantile(s, .05), hi=np.quantile(s, .95), actual=act[Y],
                             err_pct=100 * (s.mean() / act[Y] - 1), entries_sim=e.mean(), entries_actual=actE[Y], closures_sim=c.mean(),
                             closures_actual=int(CO[Y - 1].ev.sum()), nowcast_E=nc))
    hz21 = fit_hazard([2021]); em22 = fb.entry_model(2022)              # 2023 동기화 예측과 같은 정보 집합에서 출발, 이후 갱신 없음
    sims = [episode(Twin(hz21, em22, 2022, [2023, 2024, 2025, 2026], seed=r, sigma_u=0.0)) for r in range(40)]
    for i, Y in enumerate(range(2023, 2027)):
        s = np.array([o.stock_after.iloc[i] for o in sims])
        rows.append(dict(year=Y, mode='개방 루프(2022 출발, 이후 갱신 없음)', stock_sim=s.mean(), lo=np.quantile(s, .05), hi=np.quantile(s, .95), actual=act[Y], err_pct=100 * (s.mean() / act[Y] - 1)))
    SY = pd.DataFrame(rows); SY.to_csv(os.path.join(OUT, 'twin_sync.csv'), index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 250); print('[동기화 검증]'); print(SY.round(1).to_string(index=False))
    print(f'완료 {time.time() - t0:.0f}초')
