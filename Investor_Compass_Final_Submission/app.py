import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from engine import estimate,weights,simulate,verify,metrics
ROOT=Path(__file__).parent
st.set_page_config(page_title='Investor Compass 3',layout='wide')
q=json.loads((ROOT/'questions.json').read_text()); cfg=q['CONFIG']; qs=q['BG']+q['Q']
@st.cache_data
def load():return pd.read_csv(ROOT/'adjusted_close_prices.csv',index_col=0,parse_dates=True)
p=load(); st.title('Investor Compass 3.0'); st.caption('人本智能理財研究平台｜歷史模擬，非實際下單')
page=st.sidebar.radio('功能',['問卷與確認','財務健檢','市場展望','投資組合','BL 實驗室','回測與交易','模擬客戶','行為教練'])
size=st.sidebar.select_slider('字級',['標準','大字','特大'],value='標準'); st.markdown(f'<style>html,body,[class*=stMarkdown]{{font-size:{[16,19,22][["標準","大字","特大"].index(size)]}px}}</style>',unsafe_allow_html=True)
if page=='問卷與確認':
 a={}
 for item in qs:
  k=item['id']; label=item['q']; opts=item.get('opts')
  if opts:a[k]=st.radio(label,range(len(opts)),format_func=lambda i,o=opts:o[i],index=None,key=k)
  elif k=='b1':a[k]=st.number_input(label,18,100,30,key=k)
  elif k=='b5':a[k]=st.number_input(label,1,1000000000,100000,key=k)
  else:a[k]=st.slider(label,0,int(a['b5']),0,key=k)
 st.progress(sum(v is not None for v in a.values())/len(a))
 if all(v is not None for v in a.values()):
  score=lambda k:100*a[k]/(len(next(x['opts'] for x in qs if x['id']==k))-1)
  br=np.mean([score('q'+str(i)) for i in [1,2,3,4,6,7]]+[100*a['q5']/a['b5']]); inc=cfg['income'][a['b2']]; assets=cfg['assets'][a['b4']]; clip=lambda x:np.clip(x,0,100)
  cap=np.mean([clip(cfg['disposable'][a['b3']]/inc*100),100-clip(a['b5']/assets*100),clip(100-cfg['debt'][a['b6']]*2),clip((np.log10(assets)-4.5)/3*100),clip((np.log10(inc)-4.2)/1.5*100)]+[score('q'+str(i)) for i in range(12,16)])
  upper=[100000,300000,500000,1000000,3000000,5000000,10000000,float('inf')][a['b4']]; blocked=a['b5']>upper
  if blocked:st.error('預計投入金額超過所選金融資產區間上限，請修正。')
  if br-cap>=15 or (a['q3']==0 and br>60):st.warning('風險意願與財務條件可能不一致。'); clarify=st.radio('這筆資金是否可延後使用？',['不確定','不可延後','可以延後']); limit=30 if clarify!='可以延後' else 100
  else:limit=100
  if st.button('確認答案並產生輪廓',disabled=blocked):st.session_state.profile={'br':round(br),'cap':round(cap),'stock':min(br,cap,limit)/100,'capital':a['b5'],'bias':[100-score('q'+str(i)) for i in range(8,12)],'answers':a}
profile=st.session_state.get('profile',{'br':60,'cap':50,'stock':.5,'capital':100000,'bias':[50]*4})
st.sidebar.caption('已確認輪廓' if 'profile' in st.session_state else '目前使用示範輪廓')
if page=='問卷與確認' and 'profile' in st.session_state:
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
 if st.button('執行回測'):
  curves={}; results=[]
  for name,stock,d in profiles:
   for model in ['MVO','BL','Equal']:
    v,t,g=simulate(p,start,end,capital,fee,stock,d,model,freq);key=name+' '+model;curves[key]=v.value;results.append({'策略':key,**metrics(v,capital,p[benchmark]),'對帳最大誤差':verify(p,v,t,capital)});st.download_button(key+' 交易 CSV',t.to_csv(index=False),key+'_trades.csv');st.download_button(key+' 目標 CSV',g.to_csv(index=False),key+'_targets.csv')
  st.line_chart(pd.DataFrame(curves)); wealth=pd.DataFrame(curves); st.subheader('歷史回撤'); st.line_chart(wealth/wealth.cummax().clip(lower=capital)-1);st.dataframe(pd.DataFrame(results));st.download_button('每日淨值',pd.DataFrame(curves).to_csv(),'wealth.csv');st.download_button('績效',pd.DataFrame(results).to_csv(index=False),'metrics.csv')
if page=='行為教練':
 shock=st.slider('股票假設跌幅',0,100,30);st.metric('情境損失',f"NT$ {profile['capital']*profile['stock']*shock/100:,.0f}");st.bar_chart(pd.Series(profile['bias'],index=['損失趨避','從眾','過度自信','情緒交易']));note=st.text_area('投資理由與重新評估條件');st.download_button('下載決策備忘錄',note,'journal.txt')
