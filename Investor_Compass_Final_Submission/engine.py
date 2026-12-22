import numpy as np
import pandas as pd
from scipy.optimize import minimize

def weights(mu,cov,delta,cap=1):
 n=len(mu); x=np.ones(n)/n
 r=minimize(lambda w:delta/2*w@cov@w-mu@w,x,jac=lambda w:delta*cov@w-mu,bounds=[(0,cap)]*n,constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP',options={'ftol':1e-11})
 if not r.success: raise ValueError(r.message)
 return r.x

def estimate(p,confidence=.5):
 r=p.pct_change().dropna(); mu=r.mean().values*252; cov=r.cov().values*252+np.eye(p.shape[1])*1e-8; prior=2.5*cov@np.ones(len(mu))/len(mu); momentum=(p.iloc[-1]/p.iloc[-127]-1).values*2-.01; view=prior+0.15*np.tanh((momentum-prior)/0.30); post=prior if np.all(np.asarray(confidence)==0) else prior+cov@np.linalg.solve(cov+np.diag(np.diag(cov))*((1-np.asarray(confidence))/np.maximum(np.asarray(confidence),1e-8)),view-prior)
 return mu,cov,prior,view,post

def simulate(p,start,end,capital,fee,stock,delta,model='BL',frequency='Monthly',confidence=.5,behavior=None,adaptive=False,emotion=False):
 cash=float(capital); units=np.zeros(p.shape[1]); rows=[]; trades=[]; targets=[]; last=None
 for i in range(253,len(p)):
  d=p.index[i]
  if d<pd.Timestamp(start) or d>pd.Timestamp(end):continue
  price=p.iloc[i].values; key=(d.year,d.month if frequency=='Monthly' else (d.month-1)//3) if frequency!='Hold' else 0
  hist=p.iloc[max(0,i-757):i]; market=hist.pct_change().dropna().mean(axis=1); recent=market.iloc[-20:]; vol=recent.std()*np.sqrt(252); trend=(1+recent).prod()-1
  regime=0.65 if adaptive and vol>0.25 else 1.0
  mood=(0.25 if trend < -0.08 else 1.0) if emotion else 1.0
  trade_key=(key,mood)
  if trade_key!=last:
   conf=confidence if behavior is None else confidence*(1-0.5*max(behavior[1],behavior[2])/100)
   mu,cov,prior,view,post=estimate(hist,conf); cap=1 if behavior is None else max(1/len(mu),1-0.65*behavior[2]/100)
   exposure=stock*regime*mood
   w=(np.ones(len(mu))/len(mu) if model=='Equal' else weights(post if model=='BL' else mu,cov,delta/regime,cap))*exposure
   value=cash+units@price; lo,hi=0,value
   for _ in range(60):
    mid=(lo+hi)/2
    if mid+fee*np.abs(mid*w-units*price).sum()>value:hi=mid
    else:lo=mid
   target=lo*w/price; change=target-units
   for j in np.argsort(change):
    q=change[j]
    if abs(q)<1e-10:continue
    amount=q*price[j]; cost=abs(amount)*fee; cash-=amount+cost; units[j]+=q
    trades.append([d,p.index[i-1],p.columns[j],q,price[j],cost,cash])
   targets.append([d,*w,1-w.sum()]); last=trade_key
  rows.append([d,cash+units@price,cash])
 if not rows:raise ValueError('期間沒有可用資料')
 return pd.DataFrame(rows,columns=['date','value','cash']).set_index('date'),pd.DataFrame(trades,columns=['date','signal','asset','units','price','fee','cash_after']),pd.DataFrame(targets,columns=['date',*p.columns,'Cash'])

def verify(p,curve,trades,capital):
 cash=capital; units=np.zeros(p.shape[1]); err=0
 for d,row in curve.iterrows():
  for t in trades[trades.date==d].itertuples():
   assert t.signal<d; cash-=t.units*t.price+t.fee; units[p.columns.get_loc(t.asset)]+=t.units
  err=max(err,abs(cash+units@p.loc[d].values-row.value),abs(cash-row.cash))
 return err

def metrics(curve,capital,benchmark):
 v=curve.value; r=v.pct_change().dropna(); b=benchmark.reindex(v.index).pct_change().dropna(); x=b.values-.01/252;y=r.values-.01/252; beta=np.cov(x,y)[0,1]/np.var(x,ddof=1) if np.std(x)>0 else np.nan; alpha=(y.mean()-beta*x.mean())*252; te=(r-b).std()*np.sqrt(252); dd=v/np.maximum.accumulate(np.maximum(v.values,capital))-1
 return dict(Return=v.iloc[-1]/capital-1,CAGR=(v.iloc[-1]/capital)**(365.2425/max(1,(v.index[-1]-v.index[0]).days))-1,Vol=r.std()*np.sqrt(252),Sharpe=y.mean()/r.std()*np.sqrt(252) if r.std()>0 else np.nan,Drawdown=dd.min(),Alpha=alpha,Beta=beta,TrackingError=te,InformationRatio=(r-b).mean()*252/te if te>0 else np.nan)
