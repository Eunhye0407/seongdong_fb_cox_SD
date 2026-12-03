"""8b단계: SD 위험식의 변수 선택 근거 — 업력 형태 비교와 자동화 효과 λ의 식별 가능성

기말 레포트 표 5(변수 선택 결과) 중 8단계 출력만으로는 확인할 수 없던 두 항목을 재현한다.

(1) 업력 형태  8단계 점포-연 cloglog(19,625건)에서 업력을 ln(1+업력), 선형, 선형+제곱으로 바꿔 AIC·우도와
               시간 밖 AUC(2021~2023 전이로 학습 → 2024·2025 전이 평가), 그리고 BIZ200·C200 계수가 바뀌는지 비교한다.
               결과: AIC는 선형(−21)·선형+제곱(−38)이 ln보다 낫지만 BIZ200 HR은 0.968~0.969로 같다 → 결론에 영향 없음.
(2) λ 식별     10단계는 자동화형 점포가 주변에 주는 집적 효과를 λ만큼 잃는다고 가정한다(BIZ* = BIZ200 − λ·D200).
               자료에서 λ를 추정할 수 있는지 보기 위해, 각 점포의 반경 200m 이웃 업종별 자동화 언급률 합 D200
               (data/interim/category_automation_rates.csv의 automation_rate)을 만들어
               (a) corr(BIZ200, D200), (b) 8단계 식에 D200/10을 더했을 때의 계수와 p,
               (c) BIZ*(λ) = BIZ200 − λ·D200 하나만 넣었을 때 λ 격자의 프로파일 우도와 95% 구간(우도비 3.84 기준)을 본다.
(3) 위험식 보완  기말 레포트 5.9절 표 15. 평가 연도(2023·2024·2025) 이전 전이로만 학습한 위험식의 점포 단위 시간 밖 AUC를
               표 10 사양(8단계), + 동·연도 고정효과, + 개업 1년 차 더미(15단계 채택 사양) 세 가지로 비교한다.

입력  8단계 모듈(코호트 5개), data/interim/category_automation_rates.csv
출력  outputs/yearly/var_check_age.csv, var_check_lambda.csv, var_check_hazard_auc.csv, var_check_log.txt
실행  python code/08b_variable_checks.py > outputs/yearly/var_check_log.txt   (약 1분)
"""
import os, sys, importlib.util, warnings
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('sd', os.path.join(W, 'code', '08_sd_simulation.py'))
sd = importlib.util.module_from_spec(spec); spec.loader.exec_module(sd)
OUT = sd.OUT
RATE = pd.read_csv(os.path.join(W, 'data', 'interim', 'category_automation_rates.csv'), encoding='utf-8-sig').set_index('category_name').automation_rate

def panel():
    rows = []
    for Y in sd.YEARS:
        S = sd.attrs(sd.CO[Y]); C, B = sd.counts(S); X = sd.design(S, C, B)
        P = S[['x', 'y']].values; r = S.cat.map(RATE).fillna(RATE.mean()).values
        nb = cKDTree(P).query_ball_point(P, sd.RAD)
        D = np.array([r[j].sum() - r[i] for i, j in enumerate(nb)])          # 자기 자신 제외
        X['D200'] = D / 10; X['age'] = S.age.values; X['y'] = sd.CO[Y].ev.values; X['id'] = S.id.values; X['year'] = Y
        rows.append(X)
    return pd.concat(rows, ignore_index=True)

def glm(y, X, g=None):
    fam = sm.families.Binomial(link=sm.families.links.CLogLog())
    return sm.GLM(y, X, family=fam).fit(cov_type='cluster', cov_kwds={'groups': g}) if g is not None else sm.GLM(y, X, family=fam).fit()

if __name__ == '__main__':
    P = panel(); y = P.y.values; g = pd.factorize(P.id)[0]
    base = [c for c in P.columns if c not in ('y', 'id', 'year', 'D200', 'age', 'log_age') and (P[c].std() > 0 or c == 'const')]
    print(f'[패널] 점포-연 {len(P)}건, 폐업 {int(y.sum())}건')

    # (1) 업력 형태
    P['age_lin'] = P.age; P['age_sq'] = P.age ** 2 / 100
    specs = {'ln(1+업력) [채택]': ['log_age'], '선형 업력': ['age_lin'], '선형 + 제곱': ['age_lin', 'age_sq']}
    rows = []
    tr, te = P.year <= 2023, P.year >= 2024
    for name, cols in specs.items():
        X = P[base + cols]; m = glm(y, X, g); m0 = glm(y, X)
        mt = glm(y[tr], X[tr]); auc = roc_auc_score(y[te], X[te].values @ mt.params.values)
        rows.append(dict(spec=name, aic=m0.aic, llf=m0.llf, k=X.shape[1], oos_auc_2024_2025=auc,
                         hr_BIZ200=np.exp(m.params.BIZ200), p_BIZ200=m.pvalues.BIZ200, hr_C200=np.exp(m.params.C200), p_C200=m.pvalues.C200,
                         **{f'hr_{c}': np.exp(m.params[c]) for c in cols}, **{f'p_{c}': m.pvalues[c] for c in cols}))
    A = pd.DataFrame(rows); A.to_csv(os.path.join(OUT, 'var_check_age.csv'), index=False, encoding='utf-8-sig')
    print('[업력 형태]'); print(A.round(4).to_string(index=False))
    print('  → 적합도(AIC)는 선형·선형+제곱이 더 좋지만 BIZ200·C200 계수는 거의 같다. SD(8·10·12~14단계)는 ln(1+업력)을 유지한다.')

    # (2) λ 식별
    r = np.corrcoef(P.BIZ200, P.D200)[0, 1]
    m = glm(y, P[base + ['log_age', 'D200']], g)
    print(f'\n[λ 식별] corr(BIZ200, D200) = {r:.4f}')
    print(f'  BIZ200 + D200 동시 투입: BIZ200 계수 {m.params.BIZ200:.4f} (p = {m.pvalues.BIZ200:.3f}), D200 계수 {m.params.D200:.4f} (SE {m.bse.D200:.4f}, p = {m.pvalues.D200:.3f})')
    nb = [c for c in base if c != 'BIZ200'] + ['log_age']
    grid = np.r_[np.arange(-40, -5, 5.0), np.arange(-5, 5.01, 0.5), np.arange(10, 61, 5.0)]
    L = []
    for lam in grid:
        X = P[nb].copy(); X['BIZstar'] = P.BIZ200 - lam * P.D200
        L.append(dict(lam=lam, llf=glm(y, X).llf))
    L = pd.DataFrame(L); L['lr'] = 2 * (L.llf.max() - L.llf); L.to_csv(os.path.join(OUT, 'var_check_lambda.csv'), index=False, encoding='utf-8-sig')
    ok = L[L.lr <= 3.84].lam
    print(f'  프로파일 우도 최대 λ = {L.loc[L.llf.idxmax(), "lam"]:.1f}, 95% 구간(격자) [{ok.min():.1f}, {ok.max():.1f}]'
          f"{' (격자 하한에 닿음)' if ok.min() == grid.min() else ''}{' (격자 상한에 닿음)' if ok.max() == grid.max() else ''}")
    sub = L.set_index('lam').llf
    print(f'  λ = 0 / 0.5 / 1.0의 로그우도: {sub[0.0]:.3f} / {sub[0.5]:.3f} / {sub[1.0]:.3f}  (최대 차이 {sub[[0.0, 0.5, 1.0]].max() - sub[[0.0, 0.5, 1.0]].min():.3f})')
    print('  → λ는 이 자료로 식별되지 않으므로 10단계에서는 λ = 0.5를 기준, 1.0을 민감도로 둔다.')

    # (3) 위험식 보완: 시간 밖 AUC (기말 레포트 표 15)
    folds = (([2021, 2022], 2023), ([2021, 2022, 2023], 2024), ([2021, 2022, 2023, 2024], 2025))
    fam = sm.families.Binomial(link=sm.families.links.CLogLog()); X10 = base + ['log_age']; H = []
    H.append({'spec': '표 10 사양(8단계)', **{te: roc_auc_score(P[P.year == te].y, P[P.year == te][X10].astype(float) @
              sm.GLM(P[P.year < te].y, P[P.year < te][X10].astype(float), family=fam).fit().params) for _, te in folds}})
    for env, name in (('0', '+ 동·연도 고정효과'), ('1', '+ 개업 1년 차 [15단계 채택]')):
        os.environ['AGE1'] = env
        sp = importlib.util.spec_from_file_location(f'tw{env}', os.path.join(W, 'code', '15_digital_twin.py'))
        tw = importlib.util.module_from_spec(sp); sys.modules[f'tw{env}'] = tw; sp.loader.exec_module(tw); row = {'spec': name}
        for tr, te in folds:
            hz = tw.fit_hazard(tr); st = tw.state_from(tw.CO[te]); C, B, _, _ = tw.counts(st)
            row[te] = roc_auc_score(tw.CO[te].ev.values, tw.lin(hz['beta'], st, C, B))
        H.append(row)
    H = pd.DataFrame(H); H['mean'] = H[[2023, 2024, 2025]].mean(axis=1)
    H.to_csv(os.path.join(OUT, 'var_check_hazard_auc.csv'), index=False, encoding='utf-8-sig')
    print('\n[위험식 보완: 시간 밖 AUC, 평가 연도별]'); print(H.round(3).to_string(index=False))
