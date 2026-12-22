import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

def explain(what, result, next_step, technical=''):
    with st.container(border=True):
        st.markdown('**圖表解讀**')
        st.write(what)
        st.markdown('**你的結果**')
        st.write(result)
        st.markdown('**可考慮的下一步**')
        st.write(next_step)
        if st.session_state.get('reading_mode')=='專業模式' and technical:
            st.caption(technical)

def profile_explain(pr):
    gap=pr['br']-pr['cap']
    explain('雷達圖呈現風險意願、財務能力與四項行為特徵。',f"風險意願 {pr['br']:.0f} 分，財務能力 {pr['cap']:.0f} 分；股票上限 {pr['stock']:.0%}。"+(' 意願高於能力。' if gap>0 else ' 財務能力不低於意願。'), '若意願高於能力，優先檢查生活費、負債及緊急預備金；否則仍須確認投資期限。','分數是問卷規則結果，不是臨床或統計診斷。')

def performance_explain(m):
    if '策略' not in m or m.empty:return
    parts=[]
    for col,label in [('CAGR','年化報酬'),('Sharpe','夏普比率')]:
        if col in m:
            v=pd.to_numeric(m[col],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna()
            if len(v):
                i=v.idxmax();parts.append(f"{label}最高：{m.loc[i,'策略']}（{v.loc[i]:.2%}）" if col=='CAGR' else f"{label}最高：{m.loc[i,'策略']}（{v.loc[i]:.2f}）")
    explain('年化報酬衡量成長速度；夏普比率衡量每單位波動的超額報酬；最大回撤衡量歷史高點至低點的跌幅。','；'.join(parts) or '有效績效數據不足。','比較報酬時同時檢查最大回撤及財務承受能力；歷史排名不保證未來。','Sharpe 使用年化超額報酬與波動率；依 engine.metrics 的實際定義。')

def historical_chart(fig, dates):
    dates=pd.DatetimeIndex(pd.to_datetime(dates))
    if len(dates)==0:return fig
    lo,hi=dates.min(),dates.max()
    for start,end,label,color in [('2015-06-01','2016-02-29','全球市場震盪','#A38AB9'),('2018-03-01','2019-12-31','貿易摩擦觀察期','#D8AD55'),('2020-03-11','2020-06-30','疫情初期市場震盪','#D99A42'),('2020-07-01','2021-12-31','疫情期間','#7895BD'),('2022-01-01','2023-05-05','疫情後期／升息交疊','#147D79'),('2023-05-06','2024-12-31','AI發展觀察期','#7895BD')]:
        a,b=max(lo,pd.Timestamp(start)),min(hi,pd.Timestamp(end))
        if a<b:
            fig.add_vrect(x0=a.to_pydatetime(),x1=b.to_pydatetime(),fillcolor=color,opacity=.12,line_width=0,layer='below',annotation_text=label,annotation_position='top left')
    fig.update_xaxes(title='日期',type='date')
    return fig

def history_line(data,title='',percent=False,area=False):
    fig=(px.area if area else px.line)(data,title=title,labels={'index':'日期','variable':'系列','value':'數值'})
    if percent:fig.update_yaxes(tickformat='.0%')
    try:
        fig=historical_chart(fig,data.index)
    except Exception as exc:
        st.caption(f'事件背景暫無法顯示：{exc}')
    try:
        st.plotly_chart(fig,use_container_width=True)
    except Exception as exc:
        st.warning(f'互動圖表無法顯示，改用基本圖表：{exc}')
        st.line_chart(data)
    
    if len(data)>1:
        d=pd.DataFrame(data).apply(pd.to_numeric,errors='coerce'); valid=d.dropna(how='all',axis=1)
        if not valid.empty:
            if '回撤' in title:
                lows=valid.min().dropna(); name=lows.idxmin(); explain('回撤是相對歷史高點的跌幅。',f'{name} 最深回撤 {lows[name]:.1%}。','檢查此跌幅是否超過可承受損失；未來可能更深。')
            elif area:
                last=valid.iloc[-1].dropna(); explain('每次再平衡後各商品的目標權重。',f'最後一期最大權重：{last.idxmax()}（{last.max():.1%}）。' if len(last) else '最後一期資料不足。','檢查權重集中及交易成本。')
            else:
                change=(valid.iloc[-1]/valid.iloc[0].replace(0,np.nan)-1).replace([np.inf,-np.inf],np.nan).dropna(); explain('曲線顯示期間內資產價值或類別指數變化。',f'期間變化最高：{change.idxmax()}（{change.max():.1%}）。' if len(change) else '起訖資料不足。','比較下跌期間及波動，不單看期末排名。')
    st.caption('背景色為重大市場事件觀察區間（研究分段），不代表報酬變化由單一事件造成；僅標示資料涵蓋期間。')

from sklearn.covariance import LedoitWolf
from multi import GROUPS,SECTORS,STOCKS,TICKERS,EQUITY,download,allocate,backtest
from engine import metrics
GROUP={t:g for g,ts in GROUPS.items() for t in ts}
SECTOR={t:g for g,ts in SECTORS.items() for t in ts}
ANALYSIS_PAGES=['多資產投資偏好','市場展望','投資組合','BL 實驗室','回測與交易','投資人情境分析','行為教練','進階策略研究','目標達成模擬','互動投資儀表板']
@st.cache_data(ttl=86400,max_entries=12)
def fetch(ts,long_history=False):return download(ts,long_history)
@st.cache_data(ttl=86400,max_entries=48,show_spinner=False)
def cached_backtest(p,*args):
 return backtest(p,*args)

def select_assets(columns,limit):
 pools=[[t for t in ts if t in columns] for ts in GROUPS.values()]; out=[]
 while any(pools) and len(out)<limit:
  for pool in pools:
   if pool and len(out)<limit:out.append(pool.pop(0))
 return out

def render(page,profile,demos,rules):
 st.header(page+'｜多資產分析')
 settings=st.session_state.setdefault('asset_settings',dict(tickers=TICKERS.copy(),goal='綜合配置',limit=.15,confidence=.5))
 if page=='多資產投資偏好':
  groups=st.multiselect('資產類別',list(GROUPS),default=list(GROUPS)); sectors=st.multiselect('個股產業',list(SECTORS),default=list(SECTORS)); markets=st.multiselect('商品上市市場',['台灣','美國'],default=['台灣','美國']); options=[t for g in groups for t in GROUPS[g] if (t not in STOCKS or SECTOR[t] in sectors) and ('台灣' if t.endswith('.TW') else '美國') in markets]
  chosen=st.multiselect('個別商品',options,default=[t for t in options if t in settings['tickers']]); goal=st.selectbox('投資目標',['綜合配置','資本成長','穩定收益','資產保值','降低波動'],index=['綜合配置','資本成長','穩定收益','資產保值','降低波動'].index(settings['goal'])); limit=st.select_slider('單一商品上限',[.10,.15,.25],value=settings['limit'],format_func=lambda x:f'{x:.0%}')
  if st.button('儲存全站投資偏好',type='primary',disabled=not chosen):
   settings.update(tickers=chosen,goal=goal,limit=limit);st.session_state.pop('asset_prices',None);st.success('已儲存，全站分析共用此設定。')
 st.caption(f"已儲存商品 {len(settings['tickers'])} 種＋現金｜{settings['goal']}｜單一商品上限 {settings['limit']:.0%}")
 if page=='互動投資儀表板':
  p=st.session_state.get('asset_prices')
  if st.session_state.get('history_request')!=tuple(settings['tickers']):p=None
  dashboard(p,profile,settings);return
 mode=st.radio('歷史資料範圍',['完整所選商品（共同交易日）','2015年起長期研究（僅早期已上市商品）'],key='history_mode_'+page+'_'+str(st.session_state.get('long_history',False)),index=int(st.session_state.get('long_history',False)))
 long_history=mode.startswith('2015')
 if st.button('載入／更新真實歷史價格',key='fetch_'+page):
  try:
   with st.spinner('下載共同交易日資料…'): st.session_state.asset_prices=fetch(tuple(settings['tickers']),long_history); st.session_state.long_history=long_history; st.session_state.history_request=tuple(settings['tickers'])
  except Exception as e:st.error(str(e))
 p=st.session_state.get('asset_prices')
 if p is None or st.session_state.get('history_request')!=tuple(settings['tickers']) or st.session_state.get('long_history')!=long_history:
  if page=='互動投資儀表板':dashboard(None,profile,settings);return
  st.info('請先載入真實歷史價格；未下載成功時不產生虛構績效。');return
 if len(p)<254:st.error('共同交易日不足254筆');return
 st.caption(f'{p.index[0].date()} 至 {p.index[-1].date()}｜台幣調整價｜共同交易日 {len(p)}')
 excluded=[t for t in settings['tickers'] if t not in p.columns]
 if excluded:st.warning('長期研究排除較晚上市或缺少早期資料的商品：'+', '.join(excluded))
 if page=='互動投資儀表板':
  dashboard(p,profile,settings);return
 h=p.tail(757); r=h.pct_change().dropna(); mu=r.mean().values*252; cov=LedoitWolf().fit(r).covariance_*252+np.eye(p.shape[1])*1e-8
 goal=settings['goal'];limit=settings['limit'];conf=settings['confidence'];delta=lambda pr:10-8*min(pr['br'],pr['cap'])/100
 def alloc(pr,model='BL',bias=True,adaptive=True,c=None):return allocate(h,pr['stock'],delta(pr),model,goal,pr['bias'] if bias else None,adaptive,limit,conf if c is None else c)
 def grouped(w,kind=GROUP):
  a=pd.Series(w,index=p.columns).groupby(lambda t:kind.get(t,'其他')).sum();a['現金']=max(0,1-w.sum());return a
 def charts(w):
  a=grouped(w);st.plotly_chart(px.pie(names=a.index,values=a.values,hole=.55,title='資產類別配置'),use_container_width=True)
  explain('資產類別圖顯示資金分配。',f'最大類別 {a.idxmax()}：{a.max():.1%}；現金 {a.get("現金",0):.1%}。','確認現金足以支應近期需求，並檢查集中風險。')
  a=grouped(w,{t:'台灣上市' if t.endswith('.TW') else '美國上市' for t in p.columns});st.bar_chart(a);st.caption('上市市場非 ETF 穿透地區曝險。');explain('上市市場分布不等於實際營收地區。',f'最大配置：{a.idxmax()} {a.max():.1%}。','檢查匯率與跨市場風險。')
  a=grouped(w,{t:SECTOR.get(t,'ETF（未穿透）') for t in p.columns});st.bar_chart(a);explain('直接個股產業及ETF配置。',f'最大分類：{a.idxmax()} {a.max():.1%}。','ETF可能持有相同個股，需另查成分。')
  risk=w*(cov@w);total=risk.sum();st.dataframe(pd.DataFrame({'商品':p.columns,'權重':w,'風險貢獻比例':risk/total if total>0 else risk}).style.format({'權重':'{:.2%}','風險貢獻比例':'{:.2%}'}));st.caption('負風險貢獻表示分散效果；現金報酬假設0。');explain('風險貢獻衡量各商品對組合波動的影響。',f'最大風險貢獻：{p.columns[np.argmax(risk)]}（{risk.max()/total:.1%}）。' if total>0 else '組合估計風險為零。','檢查高風險貢獻商品是否過度集中。')
 w=alloc(profile) if page in ['多資產投資偏好','投資組合','行為教練','目標達成模擬'] else None
 profile_explain(profile)
 if page in ['多資產投資偏好','投資組合']:
  charts(w)
  st.plotly_chart(px.imshow(r.corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r',title='資產相關性'),use_container_width=True)
  corr=r.corr(); pairs=corr.where(np.triu(np.ones(corr.shape),1).astype(bool)).stack(); explain('相關性越接近1，商品越容易同方向變動。',f'最高相關組合：{pairs.idxmax()[0]} 與 {pairs.idxmax()[1]}（{pairs.max():.2f}）。' if len(pairs) else '商品不足以比較。','高相關商品不一定能有效分散風險。')
  from scipy.optimize import minimize
  eq=np.array([t in EQUITY for t in p.columns]);upper=np.array([min(limit,.15) if GROUP[t]=='黃金及商品 ETF' else limit for t in p.columns]);cons=[{'type':'ineq','fun':lambda z:1-z.sum()},{'type':'ineq','fun':lambda z:profile['stock']-z[eq].sum()}]
  for ts in SECTORS.values():
   mask=np.array([t in ts for t in p.columns]);cons.append({'type':'ineq','fun':lambda z,m=mask:.30-z[m].sum()})
  frontier=[]
  for d in np.geomspace(.05,100,18):
   fit=minimize(lambda z:d/2*z@cov@z-mu@z,np.zeros(len(mu)),bounds=list(zip(np.zeros(len(mu)),upper)),constraints=cons,method='SLSQP')
   if fit.success:frontier.append((np.sqrt(fit.x@cov@fit.x),fit.x@mu))
  st.plotly_chart(px.line(pd.DataFrame(frontier,columns=['年化波動','年化歷史報酬']),x='年化波動',y='年化歷史報酬',markers=True,title='限制型 MVO 近似效率前緣').update_layout(xaxis_tickformat='.0%',yaxis_tickformat='.0%'),use_container_width=True);st.caption('前緣使用基本商品、股票與產業限制；不含行為與自適應額外限制。');explain('效率前緣比較模型估計的報酬與波動。',f'成功求解 {len(frontier)} 個配置點。','不要只選最高估計報酬；依可承受波動比較。','SLSQP 限制型 MVO；歷史均值及 Ledoit-Wolf 共變異數。')
 if page=='市場展望':
  st.dataframe(pd.DataFrame({'歷史年化平均':mu,'年化波動':np.sqrt(np.diag(cov))},index=p.columns).style.format('{:.2%}'));history_line(pd.DataFrame({g:(1+p[[t for t in ts if t in p]].pct_change().fillna(0).mean(axis=1)).cumprod() for g,ts in GROUPS.items() if set(ts)&set(p.columns)}));st.caption('類別等權每日報酬指數，非可交易績效。')
 if page=='BL 實驗室':
  c=st.slider('整體觀點信心',0.,.99,float(min(conf,.99)),.01);settings['confidence']=c
  prior=2.5*cov@np.ones(len(mu))/len(mu);momentum=(h.iloc[-1]/h.iloc[-127]-1).values*2-.01;view=prior+.15*np.tanh((momentum-prior)/.30);post=prior+cov@np.linalg.solve(cov+np.diag(np.diag(cov))*(1-c)/max(c,1e-8),view-prior)
  st.dataframe(pd.DataFrame({'歷史平均':mu,'先驗':prior,'動能觀點':view,'後驗':post,'MVO':alloc(profile,'MVO',False,False),'BL':alloc(profile,'BL',False,False,c)},index=p.columns).style.format('{:.2%}'));charts(alloc(profile,c=c));explain('BL 將先驗與投資觀點結合。',f'目前信心 {c:.0%}；後驗相對先驗最大變動 {np.max(np.abs(post-prior)):.1%}。','信心越高通常越依賴觀點；先檢查觀點依據。');st.caption('整體信心已同步至其他頁面；個別信心實驗保留於五股對照模式。')
 if page=='行為教練':
  shock=st.slider('股票同步跌幅（%）',0,100,30);st.metric('情境損失',f"NT$ {profile['capital']*w[[t in EQUITY for t in p.columns]].sum()*shock/100:,.0f}");st.bar_chart(pd.Series(profile['bias'],index=['損失趨避','群體資訊敏感度','信心校準需求','情緒影響敏感度']));charts(w);note=st.text_area('投資決策備忘錄');st.download_button('下載備忘錄',note,'journal.txt');st.caption('其他資產價格不變的假設情境。');explain('壓力測試不是預測，而是假設股票同步下跌。',f'假設損失占本金 {w[[t in EQUITY for t in p.columns]].sum()*shock/100:.1%}。','若損失超出承受能力，重新檢查股票上限及現金需求。')
 if page=='目標達成模擬':
  st.selectbox('人生目標',['退休','買房','留學','其他']);target=st.number_input('目標金額',1,value=1000000);years=st.slider('期限（年）',1,30,10);monthly=st.number_input('每月投入',0,value=5000)
  if st.button('模擬達標比例'):
   rr=pd.Series(p.pct_change().dropna().values@w,index=p.index[1:]).resample('MS').apply(lambda x:(1+x).prod()-1);draw=np.random.default_rng(42).choice(rr, size=(3000,years*12));v=np.full(3000,float(profile['capital']));paths=[np.quantile(v,[.1,.5,.9])]
   for x in draw.T:v=v*(1+x)+monthly;paths.append(np.quantile(v,[.1,.5,.9]))
   st.metric('模擬達標比例',f'{(v>=target).mean():.1%}');st.line_chart(pd.DataFrame(paths,columns=['P10','中位數','P90']).assign(目標=target));st.caption('固定權重歷史月報酬重抽樣；未計稅費通膨，非真實成功機率。');explain('模擬線顯示不同歷史重抽樣路徑的資產分布。',f'期末中位數 NT$ {np.median(v):,.0f}；相對目標差額 NT$ {np.median(v)-target:,.0f}。','若達標比例偏低，可試算延長期限或增加投入，而非直接提高風險。')
 if page=='投資人情境分析':
  rows={n:grouped(alloc(dict(br=v[0],cap=v[1],stock=v[2],capital=v[3],bias=v[4]))) for n,v in demos.items()};st.plotly_chart(px.bar(pd.DataFrame(rows).T.fillna(0),orientation='h',title='12種情境配置比較').update_layout(xaxis_tickformat='.0%'),use_container_width=True);explain('比較不同問卷輪廓下的資產配置。',f'目前比較 {len(rows)} 種示範情境。','情境是研究樣本，不是經統計驗證的客戶分群。')
 if page in ['回測與交易','進階策略研究','投資人情境分析']:
  speed=st.radio('回測模式',['快速模式','標準模式','完整研究模式'],horizontal=True,key='speed_'+page)
  count,years,default_freq={'快速模式':(8,2,'Quarterly'),'標準模式':(30,5,'Monthly'),'完整研究模式':(60,None,'Monthly')}[speed]
  bp=p[select_assets(p.columns,count)]
  earliest=p.index[253]; suggested=max(earliest,p.index[-1]-pd.DateOffset(years=years)) if years else earliest
  st.caption(f'本次使用 {len(bp.columns)} 檔；依資產類別輪流選取（固定清單順序，不依未來績效排名）。完整商品池不變。')
  with st.expander('本次回測商品'):st.write(', '.join(bp.columns))
  include_covid=st.checkbox('使用最長可回測期間（保留估計窗口）',value=years is None,key='long_period_'+page+speed);start=st.date_input('回測起始',earliest.date() if include_covid else suggested.date(),key='start_'+page+speed+str(include_covid));end=st.date_input('回測結束',p.index[-1].date());capital=st.number_input('比較本金',1,value=int(profile['capital']));freq=st.selectbox('再平衡',['Monthly','Quarterly','Hold'],index=['Monthly','Quarterly','Hold'].index(default_freq),key='freq_'+page+speed); fee=st.selectbox('成本',['市場別假設','固定0.1%','固定0.25%']);fee_override={'市場別假設':None,'固定0.1%':.001,'固定0.25%':.0025}[fee]
  names=st.multiselect('比較情境',list(demos),default=list(demos)[:3]) if page=='投資人情境分析' else ['個人'];sig=repr((settings,profile,start,end,capital,freq,fee,names,speed,tuple(bp.columns),str(p.index[0]),str(p.index[-1])));key='integrated_'+page
  if st.button('執行回測',type='primary'):
   try:
    if start>=end or not names:raise ValueError('請確認日期及情境')
    curves={};logs=[];targets=[];stats=[]; done=0; total=len(names)*(2 if page=='投資人情境分析' else 5 if page=='進階策略研究' else 4); progress=st.progress(0,text='準備回測')
    for n in names:
     pr=profile if n=='個人' else dict(zip(['br','cap','stock','capital','bias'],demos[n][:5])); variants=[('MVO','MVO',None,False,False),('BL','BL',None,False,False),('等權重限制基準','Equal',None,False,False),('行為自適應 BL','BL',pr['bias'],True,False)] if page!='進階策略研究' else [('原始 BL','BL',None,False,False),('行為修正 BL','BL',pr['bias'],False,False),('行為自適應 BL','BL',pr['bias'],True,False),('下跌減碼','BL',None,False,True),('等權重限制基準','Equal',None,False,False)]
     if page=='投資人情境分析':variants=variants[-2:]
     if speed=='快速模式' and page=='回測與交易':variants=[variants[1],variants[2]];total=len(names)*2
     results=[]
     for label,model,bias,adaptive,emotion in variants:
      try:
       progress.progress(done/total,text=f'運算 {n} {label}（{done+1}/{total}）'); v,t,g=backtest(bp,start,capital,pr['stock'],delta(pr),model,goal,bias,adaptive,limit,conf,end,freq,emotion,fee_override,progress=lambda d:progress.progress(done/total,text=f'{n} {label}：再平衡 {d.date()}'));name=n+' '+label;curves[name]=v.value;logs.append(t.assign(strategy=name));targets.append(g.assign(strategy=name));results.append((name,v)); st.line_chart(v.value); st.caption(f'{name} 已完成（本次結果）')
      except Exception as exc:st.warning(f'{n} {label} 無法完成：{exc}')
      finally:done+=1;progress.progress(done/total,text=f'已處理 {done}/{total} 種策略')
     if not results:continue
     bench=next((v.value for name,v in results if '等權重' in name),None)
     for name,v in results:
      try:stats.append({'策略':name,**metrics(v,capital,bench)})
      except Exception as exc:st.warning(f'{name} 績效指標無法計算：{exc}')
    if not curves:raise ValueError('所有策略均未完成，請檢查上方錯誤。')
    st.session_state[key]=(sig,pd.DataFrame(curves),pd.DataFrame(stats),pd.concat(logs),pd.concat(targets),capital,bp)
   except Exception as e:st.error('回測失敗：'+str(e))
  if key in st.session_state:
   saved=st.session_state[key]
   old,c,m,t,g=saved[:5]
   if old!=sig:st.warning('以下為上一次成功回測結果，並非目前設定。請重新執行回測以更新。')
   previous_capital=saved[5] if len(saved)>5 else (float(c.iloc[0].max()) if old!=sig else capital)
   history_line(c,"資產淨值");history_line(c/c.cummax().clip(lower=previous_capital)-1,"歷史回撤",percent=True);st.dataframe(m);performance_explain(m);choice=st.selectbox('權重變化策略',g.strategy.unique());history_line(g[g.strategy==choice].set_index('date').drop(columns='strategy'), '再平衡權重變化',percent=True,area=True);st.dataframe(t.tail(50))
   for label,data in [('交易',t),('權重',g),('績效',m),('淨值',c),('歷史價格',saved[6] if len(saved)>6 else p)]:st.download_button('下載'+label,data.to_csv().encode('utf-8-sig'),label+'.csv')
  if page in ['回測與交易','進階策略研究','投資人情境分析'] and key not in st.session_state:st.info('按下執行回測後，將顯示資產淨值、歷史回撤、績效及再平衡權重。')
 st.caption('研究用途：共同收盤日近似、調整價模擬單位、未計換匯價差及海外稅負；固定候選池存在存活者偏誤。')

@st.fragment
def dashboard(p,profile,settings):
 st.subheader('即時配置與風險情境')
 st.caption('滑桿即時更新；此頁是情境試算，不執行歷史最佳化，不改寫正式問卷。')
 c1,c2=st.columns(2)
 with c1:
  capital=st.number_input('本金（NT$）',1,value=int(profile['capital']),key='dash_capital')
  equity=st.slider('股票型資產比例 (%)',0,100,int(profile['stock']*100),key='dash_equity')
  bond=st.slider('剩餘資金中的債券比例 (%)',0,100,60,key='dash_bond')
  gold=st.slider('剩餘非債券資金中的商品比例 (%)',0,100,25,key='dash_gold')
 with c2:
  shock=st.slider('股票情境漲跌 (%)',-60,40,-20,key='dash_shock')
  bs=st.slider('債券情境漲跌 (%)',-30,30,-5,key='dash_bs')
  gs=st.slider('商品情境漲跌 (%)',-40,40,5,key='dash_gs')
  years=st.slider('目標年數',1,30,10,key='dash_years')
 e=equity/100;b=(1-e)*bond/100;g=(1-e-b)*gold/100;cash=1-e-b-g
 weights=np.array([e,b,g,cash]); labels=['股票型','債券','黃金及商品','現金']; change=weights@np.array([shock,bs,gs,0])/100
 cols=st.columns(3);cols[0].metric('情境損益',f'NT$ {capital*change:,.0f}',f'{change:.1%}');cols[1].metric('情境後資產',f'NT$ {capital*(1+change):,.0f}');cols[2].metric('現金比例',f'{cash:.1%}')
 if e>profile['stock']:st.warning('目前試算股票比例高於正式問卷上限；此設定僅供情境比較。')
 left,right=st.columns(2)
 with left:
  st.markdown('**情境資產配置**')
  for label,w in zip(labels,weights):
   st.write(f'{label}：{w:.1%}');st.progress(float(np.clip(w,0,1)))
 with right:
  st.markdown('**各類資產情境損益（NT$）**')
  st.bar_chart(pd.Series(capital*weights*np.array([shock,bs,gs,0])/100,index=labels,name='損益'))
 explain('調整比例及市場漲跌，觀察資產金額變化。',f'假設情境總損益 {change:.1%}，股票曝險 {e:.0%}。','比較不同跌幅下的損失是否超出可承受金額。')
 monthly=st.number_input('每月投入（NT$）',0,value=5000,key='dash_monthly'); target=st.number_input('目標金額（NT$）',1,value=1000000,key='dash_target'); rate=st.slider('假設年報酬率 (%)',-10,20,4,key='dash_rate')/100
 v=float(capital); path=[v]; rm=(1+rate)**(1/12)-1
 for _ in range(years*12):v=v*(1+rm)+monthly;path.append(v)
 st.markdown('**財務目標情境**')
 st.line_chart(pd.DataFrame({'情境資產':path,'目標':target},index=pd.Index(np.arange(len(path))/12,name='年數')))
 explain('固定假設報酬及每月投入的複利試算。',f'期末 NT$ {v:,.0f}，與目標差額 NT$ {v-target:,.0f}。','可比較投入金額及期限；固定報酬不是預測。')
 if p is not None and st.checkbox('顯示歷史固定權重分析（選用）',key='dash_history'):
  pools=[[t for t in p if t in EQUITY],[t for t in p if t in GROUPS['債券 ETF']],[t for t in p if t in GROUPS['黃金及商品 ETF']]]
  if any(w>1e-9 and not pool for w,pool in zip(weights,pools)):st.info('所選商品缺少部分資產類別，無法計算此配置的歷史風險。');return
  r=p.pct_change().dropna(); rr=sum((r[pool].mean(axis=1)*w for pool,w in zip(pools,weights) if pool),start=pd.Series(0.,index=r.index)); nav=(1+rr).cumprod(); vol=rr.std()*np.sqrt(252); sharpe=(rr.mean()*252-.01)/vol if vol>0 else np.nan
  st.metric('歷史情境年化波動',f'{vol:.1%}');st.metric('歷史情境 Sharpe',f'{sharpe:.2f}');history_line(nav.to_frame('固定權重情境'),'歷史固定權重情境');st.caption('使用已載入的真實價格、類別內等權、每日固定權重、現金零報酬、未計成本；非正式 BL/MVO 回測。')
 elif p is None:st.info('以上為數學情境。若要查看歷史分析，請先至多資產投資偏好載入真實價格。')
