import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from engine import estimate,weights,simulate,verify,metrics
ROOT=Path(__file__).parent
st.set_page_config(page_title='Investor Compass 4.0',layout='wide')
q=json.loads((ROOT/'questions.json').read_text()); cfg=q['CONFIG']; qs=q['BG']+q['Q']
@st.cache_data
def load():return pd.read_csv(ROOT/'adjusted_close_prices.csv',index_col=0,parse_dates=True)
p=load(); st.title('Investor Compass 4.0'); st.caption('人本智能理財研究平台｜歷史模擬，非實際下單')
st.markdown('''<style>[data-testid=stSidebar]{background:#eaf1f5} [data-testid=stMetric]{border:1px solid #a7bac5;border-radius:12px;padding:14px} h1,h2,h3{color:#176b70} .stButton button{border-radius:9px}</style>''',unsafe_allow_html=True)
page=st.sidebar.radio('功能',['首頁','問卷與確認','財務健檢','市場展望','投資組合','BL 實驗室','回測與交易','模擬客戶','行為教練'])
size=st.sidebar.select_slider('字級',['標準','大字','特大'],value='標準'); st.markdown(f'<style>html,body,[class*=stMarkdown]{{font-size:{[16,19,22][["標準","大字","特大"].index(size)]}px}}</style>',unsafe_allow_html=True)
if page=='首頁':
 st.header('讓投資策略配合你的生活')
 st.write('先了解風險意願與財務能力，再透過 MVO、Black-Litterman 和歷史回測比較策略。')
 c1,c2,c3=st.columns(3); c1.metric('正式問卷','15 題'); c2.metric('策略比較','3 種'); c3.metric('歷史資料',str(p.index[-1].date()))
 st.subheader('一鍵體驗｜虛擬客戶')
 demo=st.selectbox('選擇情境',['保守退休族','穩健上班族','積極長期投資人'])
 demos={'保守退休族':(25,40,.25),'穩健上班族':(60,55,.55),'積極長期投資人':(85,80,.8)}
 if st.button('載入示範輪廓',type='primary'):
  br,cap,stock=demos[demo]; st.session_state.profile=dict(br=br,cap=cap,stock=stock,capital=100000,bias=[50]*4,demo=True)
  st.success('已載入虛擬輪廓。請使用左側選單查看分析與回測。')
 st.info('示範輪廓是人工設定的教學情境，不是問卷實際計分。正式評估請前往問卷與確認。')
if page=='問卷與確認':
 a=st.session_state.setdefault('draft',{})
 groups=[('背景資料',qs[:6]),('風險意願',qs[6:13]),('行為金融',qs[13:17]),('財務能力',qs[17:])]
 section=st.radio('填答階段',[x[0] for x in groups],horizontal=True)
 for item in dict(groups)[section]:
  k=item['id']; label=item['q']; opts=item.get('opts'); prior=a.get(k)
  if opts:a[k]=st.radio(label,range(len(opts)),format_func=lambda i,o=opts:o[i],index=prior,key='v4_'+k)
  elif k=='b1':a[k]=st.number_input(label,18,100,int(prior or 30),key='v4_'+k)
  elif k=='b5':a[k]=st.number_input(label,1,1000000000,int(prior or 100000),key='v4_'+k)
  elif 'b5' in a:a[k]=st.slider(label,0,int(a['b5']),min(int(prior or 0),int(a['b5'])),key='v4_'+k+'_'+str(a['b5']))
  else:st.info('請先完成背景資料中的投資金額。')
 n=sum(a.get(x['id']) is not None for x in qs); st.progress(n/len(qs),text=f'已完成 {n}/{len(qs)} 項')
 if n==len(qs):
  a['q5']=min(a['q5'],a['b5'])
  score=lambda k:100*a[k]/(len(next(x['opts'] for x in qs if x['id']==k))-1)
  br=np.mean([score('q'+str(i)) for i in [1,2,3,4,6,7]]+[100*a['q5']/a['b5']]); inc=cfg['income'][a['b2']]; assets=cfg['assets'][a['b4']]; clip=lambda x:np.clip(x,0,100)
  cap=np.mean([clip(cfg['disposable'][a['b3']]/inc*100),100-clip(a['b5']/assets*100),clip(100-cfg['debt'][a['b6']]*2),clip((np.log10(assets)-4.5)/3*100),clip((np.log10(inc)-4.2)/1.5*100)]+[score('q'+str(i)) for i in range(12,16)])
  upper=[100000,300000,500000,1000000,3000000,5000000,10000000,float('inf')][a['b4']]; blocked=a['b5']>upper
  if blocked:st.error('預計投入金額超過所選金融資產區間上限，請修正。')
  if br-cap>=15 or (a['q3']==0 and br>60):
   st.warning('風險意願與財務條件可能不一致。'); clarify=st.radio('這筆資金是否可延後使用？',['不確定','不可延後','可以延後']); limit=30 if clarify!='可以延後' else 100
  else:limit=100
  with st.expander('確認所有答案'):
   for item in qs:
    val=a[item['id']]; st.write(item['q'],item['opts'][val] if item.get('opts') else val)
  if st.button('確認答案並產生輪廓',disabled=blocked,type='primary'):st.session_state.profile={'br':round(br),'cap':round(cap),'stock':float(min(br,cap,limit)/100),'capital':a['b5'],'bias':[float(100-score('q'+str(i))) for i in range(8,12)],'answers':dict(a)}
profile=st.session_state.get('profile',{'br':60,'cap':50,'stock':.5,'capital':100000,'bias':[50]*4})
st.sidebar.caption('目前使用示範輪廓' if profile.get('demo') or 'profile' not in st.session_state else '已確認輪廓')
if page in ['首頁','問卷與確認'] and 'profile' in st.session_state:
 st.metric('風險類型',cfg['types'][min(4,max(0,(int(profile['br'])-1)//20))][0]); st.metric('風險意願',profile['br']); st.metric('財務承受能力',profile['cap']); labels=['風險意願','財務能力','損失趨避','從眾','過度自信','情緒交易']; vals=[profile['br'],profile['cap'],*profile['bias']]; st.plotly_chart(go.Figure(go.Scatterpolar(r=vals+[vals[0]],theta=labels+[labels[0]],fill='toself')).update_layout(polar=dict(radialaxis=dict(range=[0,100])))); st.download_button('下載問卷紀錄',json.dumps(profile,ensure_ascii=False),'profile.json')
if page=='財務健檢':
 st.metric('股票配置上限（研究規則）',f"{profile['stock']:.0%}"); target=st.number_input('目標金額',1,value=200000); years=st.number_input('年數',1,50,5); st.metric('所需年複合報酬（無追加投入）',f"{(target/profile['capital'])**(1/years)-1:.2%}")
if page in ['市場展望','投資組合','BL 實驗室']:
 mu,cov,prior,view,post=estimate(p.iloc[-757:]); st.caption(f'資料截至 {p.index[-1].date()}，不是即時行情')
 if page=='市場展望':st.dataframe(pd.DataFrame({'年化歷史平均':mu,'年化波動':np.sqrt(np.diag(cov)),'動能情境':view},index=p.columns));st.line_chart(p/p.iloc[0])
 if page=='投資組合':
  rng=np.random.default_rng(42); w=rng.dirichlet(np.ones(len(mu)),10000); df=pd.DataFrame({'風險':np.sqrt(np.einsum('ij,jk,ik->i',w,cov,w)),'報酬':w@mu}); fig=px.scatter(df,x='風險',y='報酬',opacity=.25); frontier=np.array([weights(mu,cov,d) for d in np.geomspace(.01,10000,80)]); fig.add_scatter(x=np.sqrt(np.einsum('ij,jk,ik->i',frontier,cov,frontier)),y=frontier@mu,name='近似效率前緣'); mvp=weights(np.zeros(len(mu)),cov,1);fig.add_scatter(x=[np.sqrt(mvp@cov@mvp)],y=[mvp@mu],name='MVP');st.plotly_chart(fig);st.dataframe(p.pct_change().corr());st.dataframe(pd.DataFrame(cov,index=p.columns,columns=p.columns))
 if page=='BL 實驗室':
  c=st.slider('觀點信心',0.,.99,.5);mu,cov,prior,view,post=estimate(p.iloc[-757:],c);d=10-8*min(profile['br'],profile['cap'])/100;st.dataframe(pd.DataFrame({'歷史平均':mu,'先驗超額':prior,'動能觀點':view,'後驗超額':post,'MVO':weights(mu,cov,d),'BL':weights(post,cov,d)},index=p.columns))
if page in ['回測與交易','模擬客戶']:
 start=st.date_input('起始',pd.Timestamp('2023-01-01'));end=st.date_input('結束',p.index[-1]);capital=st.number_input('本金',1,value=int(profile['capital']));fee=st.selectbox('單邊成本（bps）',[0,10,25],index=1)/10000;freq=st.selectbox('再平衡',['Monthly','Quarterly','Hold']); benchmark=st.selectbox('基準',list(p.columns)); profiles=[('保守',.25,8),('穩健',.5,6),('積極',.85,3)] if page=='模擬客戶' else [('個人',profile['stock'],10-8*min(profile['br'],profile['cap'])/100)]
 if start>end: st.error('起始日不得晚於結束日'); st.stop()
 if end>p.index[-1].date() or start<p.index[253].date(): st.error('請選擇資料可用期間：'+str(p.index[253].date())+' 至 '+str(p.index[-1].date())); st.stop()
 if (end-start).days<7: st.error('請至少選擇一週期間。'); st.stop()
 if st.button('執行回測'):
  curves={}; results=[]; downloads=[]
  for name,stock,d in profiles:
   for model in ['MVO','BL','Equal']:
    v,t,g=simulate(p,start,end,capital,fee,stock,d,model,freq);key=name+' '+model;curves[key]=v.value;results.append({'策略':key,**metrics(v,capital,p[benchmark]),'對帳最大誤差':verify(p,v,t,capital)});downloads.append((key,t.to_csv(index=False),g.to_csv(index=False)))
  st.session_state['backtest_'+page]=(curves,results,downloads,capital)
 if 'backtest_'+page in st.session_state:
  curves,results,downloads,capital=st.session_state['backtest_'+page]
  st.caption('以下為上次執行結果；修改參數後請重新執行。')
  for key,t,g in downloads:
   st.download_button(key+' 交易 CSV',t,key+'_trades.csv');st.download_button(key+' 目標 CSV',g,key+'_targets.csv')
  st.line_chart(pd.DataFrame(curves)); wealth=pd.DataFrame(curves); st.subheader('歷史回撤'); st.line_chart(wealth/wealth.cummax().clip(lower=capital)-1);st.dataframe(pd.DataFrame(results));st.download_button('每日淨值',pd.DataFrame(curves).to_csv(),'wealth.csv');st.download_button('績效',pd.DataFrame(results).to_csv(index=False),'metrics.csv')
if page=='行為教練':
 shock=st.slider('股票假設跌幅',0,100,30);st.metric('情境損失',f"NT$ {profile['capital']*profile['stock']*shock/100:,.0f}");st.bar_chart(pd.Series(profile['bias'],index=['損失趨避','從眾','過度自信','情緒交易']));note=st.text_area('投資理由與重新評估條件');st.download_button('下載決策備忘錄',note,'journal.txt')
