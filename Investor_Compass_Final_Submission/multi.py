import numpy as np
import pandas as pd
from scipy.optimize import minimize
from engine import estimate
from functools import lru_cache

@lru_cache(maxsize=64)
def _estimate_cached(shape, payload):
 from sklearn.covariance import LedoitWolf
 a=np.frombuffer(payload,dtype=np.float64).reshape(shape)
 r=a[1:]/a[:-1]-1; n=shape[1]
 mu=r.mean(axis=0)*252; cov=LedoitWolf().fit(r).covariance_*252+np.eye(n)*1e-8
 prior=2.5*cov@np.ones(n)/n; momentum=(a[-1]/a[-127]-1)*2-.01
 view=prior+.15*np.tanh((momentum-prior)/.30)
 return mu,cov,prior,view,r.mean(axis=1)[-20:].std(ddof=1)*np.sqrt(252)

SECTORS={
 '半導體':['2330.TW','2454.TW','NVDA','AMD'],
 '電子硬體':['2317.TW','2382.TW','AAPL','DELL'],
 '軟體科技':['6214.TW','2471.TW','MSFT','ORCL'],
 '金融':['2882.TW','2881.TW','JPM','MA'],
 '民生消費':['1216.TW','2912.TW','KO','WMT'],
 '醫療生技':['6472.TW','1795.TW','JNJ','ABBV'],
 '能源公用':['8926.TW','6505.TW','XOM','NEE'],
 '工業製造':['2308.TW','2049.TW','CAT','HON'],
 '電信通訊':['2412.TW','3045.TW','VZ','T'],
 '原物料':['1101.TW','2002.TW','NEM','FCX']}
STOCKS=sum(SECTORS.values(),[])
GROUPS={'台灣個股':[t for t in STOCKS if t.endswith('.TW')],'美國個股':[t for t in STOCKS if not t.endswith('.TW')],'台灣 ETF':['0050.TW','006208.TW','0056.TW','00878.TW','00713.TW'],'海外 ETF':['SPY','QQQ','VT','VTI','VXUS','SCHD'],'債券 ETF':['BND','IEF','TLT','SHY','LQD'],'黃金及商品 ETF':['GLD','SLV','DBC'],'不動產 ETF':['VNQ']}
TICKERS=sum(GROUPS.values(),[])
EQUITY=sum(list(GROUPS.values())[:4],[])+GROUPS['不動產 ETF']
def prepare(raw,tickers=None):
 tickers=list(tickers or TICKERS)
 missing=[t for t in tickers+['TWD=X'] if t not in raw or raw[t].dropna().empty]
 if missing: raise ValueError('缺少資料：'+', '.join(missing))
 raw=raw.sort_index().where(raw>0)
 p=raw[tickers+['TWD=X']].dropna().copy()
 for t in tickers:
  if not t.endswith('.TW'):p[t]*=p['TWD=X']
 return p[tickers]
def download(tickers=None, long_history=False):
 import yfinance as yf
 tickers=list(tickers or TICKERS)
 raw=yf.download(tickers+['TWD=X'],start='2015-01-01',auto_adjust=True,progress=False,threads=4,timeout=15)['Close']
 if long_history:
  tickers=[t for t in tickers if t in raw and not raw[t].dropna().empty and raw[t].first_valid_index() <= pd.Timestamp("2015-02-01")]
  if not tickers:raise ValueError("所選商品沒有2015年初歷史資料")
 return prepare(raw,tickers)
def allocate(hist,stock,delta,model,goal,bias=None,adaptive=False,limit=.15,confidence=.5):
 names=list(hist.columns); n=len(names); eq=np.array([t in EQUITY for t in names]); bond=np.array([t in GROUPS['債券 ETF'] for t in names]); gold=np.array([t in GROUPS['黃金及商品 ETF'] for t in names]); conf=confidence if bias is None else confidence*(1-.5*max(bias[1:3])/100)
 a=np.ascontiguousarray(hist.to_numpy(dtype=np.float64)); mu,cov,prior,view,vol=_estimate_cached(a.shape,a.tobytes())
 post=prior+cov@np.linalg.solve(cov+np.diag(np.diag(cov))*(1-conf)/max(conf,1e-8),view-prior)
 if adaptive and vol>.25:stock*=.65;delta/=.65
 cap=.25 if bias is None else .25*(1-.5*bias[2]/100)
 upper=np.full(n,min(cap,limit)); upper[gold]=min(.15,cap,limit)
 if goal=='資產保值':stock=min(stock,.35);delta*=2
 if goal=='降低波動':delta*=2
 if goal=='穩定收益':delta*=1.5
 if goal=='資本成長':delta*=.8
 constraints=[{'type':'ineq','fun':lambda w:1-w.sum(),'jac':lambda w:-np.ones(n)},{'type':'ineq','fun':lambda w:stock-w[eq].sum(),'jac':lambda w:-eq.astype(float)}]
 for sector,tickers in SECTORS.items():
  mask=np.array([t in tickers for t in names])
  if mask.any():constraints.append({'type':'ineq','fun':lambda w,mask=mask:.30-w[mask].sum(),'jac':lambda w,mask=mask:-mask.astype(float)})
 expected=post if model=='BL' else mu
 if model=='Equal':
  objective=lambda w:np.sum((w-np.ones(n)/n)**2); jac=lambda w:2*(w-1/n)
 else:
  objective=lambda w:delta/2*w@cov@w-expected@w; jac=lambda w:delta*cov@w-expected
 r=minimize(objective,np.zeros(n),jac=jac,bounds=list(zip(np.zeros(n),upper)),constraints=constraints,method='SLSQP',options={'ftol':1e-7,'maxiter':80})
 if not r.success:raise ValueError(r.message)
 return np.maximum(r.x,0)
def backtest(p,start,capital,stock,delta,model,goal,bias=None,adaptive=False,limit=.15,confidence=.5,end=None,freq="Monthly",emotion=False,fee_override=None, progress=None):
 cash=float(capital); units=np.zeros(p.shape[1]); rows=[]; trades=[]; targets=[]; last=None
 fees=np.array([.001425 if t.endswith('.TW') else .001 for t in p.columns]); sell=fees+np.array([.003 if t in GROUPS['台灣個股'] else .001 if t in GROUPS['台灣 ETF'] else 0 for t in p.columns])
 if fee_override is not None: fees=np.full(p.shape[1],fee_override); sell=fees.copy()
 last_emotion=None
 for i in range(253,len(p)):
  d=p.index[i]; price=p.iloc[i].values
  if d<pd.Timestamp(start):continue
  if end is not None and d>pd.Timestamp(end):break
  key=(d.year,d.month) if freq=="Monthly" else (d.year,(d.month-1)//3) if freq=="Quarterly" else 0
  panic=emotion and (p.iloc[i-1]/p.iloc[i-21]-1).mean()<-.08
  if key!=last or panic!=last_emotion:
   if progress is not None:progress(d)
   w=allocate(p.iloc[max(0,i-757):i],stock*(.25 if panic else 1),delta,model,goal,bias,adaptive,limit,confidence); last_emotion=panic; value=cash+units@price; lo,hi=0,value
   for _ in range(50):
    mid=(lo+hi)/2; diff=mid*w-units*price; cost=np.maximum(diff,0)@fees+np.maximum(-diff,0)@sell
    if mid+cost>value:hi=mid
    else:lo=mid
   change=lo*w/price-units
   for j in np.argsort(change):
    q=change[j]; cost=abs(q*price[j])*(fees[j] if q>=0 else sell[j]); cash-=q*price[j]+cost; units[j]+=q
    if abs(q)>1e-9:trades.append([d,p.index[i-1],p.columns[j],q,price[j],cost,cash])
   assert cash>=-1e-5; targets.append([d,*w,1-w.sum()]);last=key
  rows.append([d,cash+units@price,cash])
 if not rows:raise ValueError('共同交易日不足')
 return pd.DataFrame(rows,columns=['date','value','cash']).set_index('date'),pd.DataFrame(trades,columns=['date','signal','asset','units','price','fee','cash_after']),pd.DataFrame(targets,columns=['date',*p.columns,'Cash'])
