import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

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
    st.plotly_chart(historical_chart(fig,data.index),use_container_width=True)
    st.caption('背景色為重大市場事件觀察區間（研究分段），不代表報酬變化由單一事件造成；僅標示資料涵蓋期間。')

from engine import estimate,weights,simulate,verify,metrics
ROOT=Path(__file__).parent
st.set_page_config(page_title='綠果｜Investor Compass',layout='wide')
q=json.loads((ROOT/'questions.json').read_text()); cfg=q['CONFIG']; qs=q['BG']+q['Q']
@st.cache_data
def load():return pd.read_csv(ROOT/'adjusted_close_prices.csv',index_col=0,parse_dates=True)
p=load()
st.markdown("""<style>
.stApp {background:#f5f8fa;color:#183344}
[data-testid=stSidebar]{background:#e4eef1;border-right:1px solid #cbdde2}
[data-testid=stMainBlockContainer], .block-container{max-width:1120px;padding-top:2.6rem}
[data-testid=stMetric]{background:white;border:1px solid #d5e3e8;border-radius:14px;padding:18px;box-shadow:0 3px 12px #18334408}
h1,h2,h3{color:#123e50!important}
.stButton button,.stDownloadButton button{border-radius:10px;border-color:#a6c5ca}
.stButton button[kind=primary]{background:#147d79;color:white;border-color:#147d79}
[data-testid=stSidebar] [data-testid=stVerticalBlock]{gap:.42rem}
[data-testid=stSidebar] .stButton button{min-height:44px;border-radius:13px;text-align:left;justify-content:flex-start;padding:10px 15px;background:#fff;border:1px solid #d1e1e5;color:#183344;box-shadow:0 2px 5px #18334408}
[data-testid=stSidebar] .stButton button[kind=primary], [data-testid=stSidebar] .stButton button[data-testid=stBaseButton-primary]{background:#147d79;color:white;border-color:#147d79}
[data-testid=stSidebar] .stButton button:hover{border-color:#147d79}
[data-testid=stRadio] [role=radiogroup]{gap:8px}
[data-testid=stRadio] label[data-baseweb=radio]{padding:12px 15px;background:white;border:1px solid #d5e3e8;border-radius:12px;min-height:46px;box-sizing:border-box;transition:background .15s,border-color .15s}
[data-testid=stRadio] label[data-baseweb=radio]:has(input:checked){background:#e0f3f0;border-color:#147d79;box-shadow:inset 0 0 0 1px #147d79}
[data-testid=stRadio] label[data-baseweb=radio]>div:first-child{border-radius:5px!important}
[data-testid=stRadio] label[data-baseweb=radio]>div:first-child>div{border-radius:3px!important}
[data-testid=stExpander] details{background:white;border:1px solid #d5e3e8;border-radius:16px;overflow:hidden}
[data-testid=stPlotlyChart], [data-testid=stDataFrame]{background:white;border:1px solid #d5e3e8;border-radius:16px;padding:8px;overflow:hidden}
[data-testid=stMetric]{border-radius:18px}
.stButton button,.stDownloadButton button{min-height:44px;border-radius:12px}
[data-baseweb=select]>div,[data-baseweb=input], [data-baseweb=base-input]{border-radius:12px!important}
@media(max-width:850px){.ic-brand{padding:20px}.ic-brand h1{font-size:1.65rem}[data-testid=stMetric]{padding:12px}}
.ic-brand{background:linear-gradient(115deg,#123e50,#147d79);padding:26px 30px;border-radius:16px;color:white;margin-bottom:24px}
.ic-brand h1{color:white!important;margin:0;font-size:2rem}.ic-brand p{color:#d9f0ef;margin:8px 0 0}
[data-testid=stSidebar] [data-testid=stHorizontalBlock] {gap:.35rem}
[data-testid=stSidebar] [data-testid=stHorizontalBlock] button {justify-content:center;text-align:center;padding:8px 4px;white-space:nowrap;font-size:.85rem}
[data-testid=stRadio] label:has(input:checked)>div:first-child {background:#147d79!important;border-color:#147d79!important}
</style><div class="ic-brand"><h1>綠果｜Investor Compass</h1><p>歷史模擬，非實際下單</p></div>""",unsafe_allow_html=True)
PAGES=['首頁','問卷與確認','財務健檢','市場展望','投資組合','BL 實驗室','回測與交易','投資人情境分析','行為教練','進階策略研究','目標達成模擬','多資產投資偏好','互動投資儀表板']
def open_survey():
 st.session_state.navigation='問卷與確認'
 st.session_state.pop('profile',None)
 st.session_state.pop('draft',None)
 for k in list(st.session_state):
  if k.startswith('survey_') or k.startswith('backtest_'):del st.session_state[k]
if st.session_state.get('navigation')=='模擬客戶': st.session_state.navigation='投資人情境分析'
if 'navigation' not in st.session_state: st.session_state.navigation=PAGES[0]
def navigate(destination):
 st.session_state.navigation=destination
with st.sidebar:
 st.markdown('### 功能選單')
 for destination in PAGES:
  st.button(destination,key='nav_'+destination,type='primary' if st.session_state.navigation==destination else 'secondary',use_container_width=True,on_click=navigate,args=(destination,))
page=st.session_state.navigation
def sidebar_choice(label, options, state_key):
 if st.session_state.get(state_key) not in options: st.session_state[state_key]=options[0]
 st.sidebar.markdown(f'**{label}**')
 def choose(value): st.session_state[state_key]=value
 cols=st.sidebar.columns(len(options))
 for col, option in zip(cols,options):
  col.button(option,key=f'choice_{state_key}_{option}',type='primary' if st.session_state[state_key]==option else 'secondary',use_container_width=True,on_click=choose,args=(option,))
 return st.session_state[state_key]
sidebar_choice('閱讀模式',['新手模式','專業模式'],'reading_mode')
size=sidebar_choice('字級',['標準','大字','特大'],'font_size_choice')
st.markdown(f'<style>html,body,[class*=stMarkdown]{{font-size:{[16,19,22][["標準","大字","特大"].index(size)]}px}}</style>',unsafe_allow_html=True)

DEMOS={
 '退休資產管理型':(25,40,.25,3000000,[85,20,15,45],'退休後重視資產保存，避免生活費受市場波動影響。'),
 '均衡配置型':(60,55,.55,500000,[45,35,35,30],'收入穩定，長期累積財富。'),
 '長期成長型':(95,90,.90,150000,[20,35,70,55],'年輕且有長期資金，願意承受高波動。'),
 '趨勢策略型':(95,35,.35,200000,[65,95,80,90],'重視市場趨勢與參與機會，財務緩衝有限。'),
 '流動性優先型':(90,30,.30,800000,[30,25,85,60],'收入不穩定，需要保留營運資金。'),
 '目標導向型':(65,20,.20,1500000,[75,40,35,50],'短期需要頭期款，不能承受太大損失。'),
 '高資產保全型':(20,95,.20,10000000,[95,15,15,65],'財務承受能力較高，優先考量本金保全。'),
 '財務自主規劃型':(98,95,.95,5000000,[25,20,55,25],'資金充足，追求長期成長。'),
 '積極成長型':(100,100,1.,100000,[10,75,95,85],'高股票曝險研究情境，不代表適合真實投資。')}
DEMOS.update({
 '資本保全型':(15,35,.15,1000000,[80,20,20,35],'以本金保全與低波動為主要需求。'),
 '穩定收益型':(40,65,.40,2000000,[55,25,25,30],'重視定期現金流與資產穩定性。'),
 '機會導向型':(85,70,.70,600000,[35,55,65,50],'重視潛在成長機會，仍須遵守財務風險限制。')})
PERSONA_EN=dict(zip(DEMOS,['Retirement Planning','Balanced Investor','Growth-Oriented','Momentum-Oriented','Liquidity-Focused','Goal-Based Investor','Wealth Preservation','Financial Independence','Aggressive Growth','Capital Preservation','Income-Oriented','Opportunity-Seeking']))
PERSONA_RULES={
 '退休資產管理型':('退休收入與資產延續','風險意願 ≤40、財務能力 20–60；另須有退休收入需求'),
 '均衡配置型':('兼顧資產成長與波動控制','風險意願與財務能力均為 40–70'),
 '長期成長型':('長期資本增值','風險意願 ≥80、財務能力 ≥80；另須有長期投資期限'),
 '趨勢策略型':('重視市場趨勢與參與機會','群體資訊敏感度 ≥70；另須確認趨勢策略偏好'),
 '流動性優先型':('保留資金調度彈性','財務能力 ≤40；另須有流動性需求'),
 '目標導向型':('為特定期限的財務目標準備資金','財務能力 ≤40（本示例）；另須確認目標與期限'),
 '高資產保全型':('財富保全與分散風險','風險意願 ≤40、財務能力 ≥80；另須確認資產保全需求'),
 '財務自主規劃型':('累積財務自主所需資產','風險意願 ≥80、財務能力 ≥80；另須確認財務自主目標'),
 '積極成長型':('高股票曝險研究情境','風險意願 ≥90、財務能力 ≥90'),
 '資本保全型':('優先保護本金','風險意願 ≤20'),
 '穩定收益型':('重視現金流與資產穩定','風險意願 21–60、財務能力 ≥50；另須確認收益需求'),
 '機會導向型':('尋求成長機會並遵守財務限制','風險意願 ≥80、財務能力 ≥60；另須確認策略偏好')}
def persona_definition(name):
 br,cap,stock,capital,bias,story=DEMOS[name]
 goal,rule=PERSONA_RULES[name]
 with st.expander('類型定義與量化依據',expanded=True):
  st.write('**核心需求：** '+goal)
  st.write('**情境參考條件：** '+rule)
  st.write(f'**本情境設定：** 風險意願 {br}/100、財務能力 {cap}/100。')
  st.write(f'**股票曝險上限：** min({br}, {cap}) ÷ 100 = {stock:.0%}；取兩者較低值，以免超出承受能力。')
  st.dataframe(pd.DataFrame({'行為指標':['損失趨避','群體資訊敏感度','信心校準需求','情緒影響敏感度'],'示範分數（0–100）':bias}),hide_index=True,use_container_width=True)
  st.caption('行為分數越高表示該特徵在示範設定中越明顯，不是臨床評估。參考條件為自行設計的非互斥情境，並非正式自動分類門檻。')
def demo_picker():
 st.subheader('投資人情境分析｜Investor Persona Analysis')
 name=st.selectbox('選擇示範投資人',list(DEMOS),key='demo_choice_'+page)
 br,cap,stock,capital,bias,story=DEMOS[name]
 st.caption(PERSONA_EN[name]); st.write(story)
 persona_definition(name)
 with st.expander("查看全部12種情境分類依據"):
  st.dataframe(pd.DataFrame([{"投資人情境":n,"核心需求":PERSONA_RULES[n][0],"參考條件":PERSONA_RULES[n][1],"風險意願":v[0],"財務能力":v[1],"股票上限":f"{v[2]:.0%}"} for n,v in DEMOS.items()]),hide_index=True,use_container_width=True)
  st.caption("正式問卷另依風險意願每20分分級；財務能力與資金期限限制另行決定股票上限。情境可重疊，不會自動貼標籤。")
 st.caption('情境分類反映財務需求與策略偏好，不代表人格判斷；行為指標為獨立研究假設。')
 c1,c2,c3=st.columns(3);c1.metric('風險意願',br);c2.metric('財務能力',cap);c3.metric('股票配置上限',f'{stock:.0%}')
 st.caption(f'示範本金 NT$ {capital:,} ｜ 股票同步下跌30%時，假設現金不變，損失 NT$ {capital*stock*.3:,.0f}')
 if br-cap>=15:st.warning('風險意願高於財務能力：配置受到財務條件限制。')
 if st.button('載入此投資人輪廓',type='primary',key='load_demo_'+page):
  st.session_state.profile=dict(br=br,cap=cap,stock=stock,capital=capital,bias=bias,demo=True,demo_name=name)
  st.session_state.pop('backtest_回測與交易',None)
  st.success('已載入 '+name+'，可前往投資組合、回測與交易或行為教練。')
 st.caption('人工設定的教學情境，非正式問卷計分或投資建議。')
if page=='首頁':
 st.header('讓投資策略配合你的生活')
 st.write('先了解風險意願與財務能力，再透過 MVO、Black-Litterman 和歷史回測比較策略。')
 c1,c2,c3=st.columns(3); c1.metric('正式問卷','15 題'); c2.metric('策略比較','3 種'); c3.metric('歷史資料',str(p.index[-1].date()))
 st.button('開始正式風險問卷',type='primary',on_click=open_survey)
 demo_picker()
if page=='投資人情境分析':
 demo_picker()
if page=='問卷與確認':
 a=st.session_state.setdefault('draft',{})
 groups=[('背景資料',qs[:6]),('風險意願',qs[6:13]),('行為金融',qs[13:17]),('財務能力',qs[17:])]
 st.header('正式風險評估')
 st.caption('6 項背景資料＋15 題正式評估。可自由切換階段，答案會保留。')
 if st.session_state.get('profile',{}).get('demo'):st.info('目前為示範輪廓；完成並確認問卷後將自動替換。')
 for section,items in groups:
  with st.expander(section,expanded=True):
   for item in items:
    k=item['id']; label=item['q']; opts=item.get('opts'); prior=a.get(k)
    if opts:a[k]=st.radio(label,range(len(opts)),format_func=lambda i,o=opts:o[i],index=prior,key='survey_'+k)
    elif k=='b1':a[k]=st.number_input(label,18,100,int(prior or 30),key='survey_'+k)
    elif k=='b5':a[k]=st.number_input(label,1,1000000000,int(prior or 100000),key='survey_'+k)
    elif 'b5' in a:a[k]=st.slider(label,0,int(a['b5']),min(int(prior or 0),int(a['b5'])),key='survey_'+k+'_'+str(a['b5']))
 n=sum(a.get(x['id']) is not None for x in qs); st.progress(n/len(qs),text=f'已完成 {n}/{len(qs)} 項')
 if n<len(qs):st.info('請完成所有題目，頁面底部將出現確認按鈕。')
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
  if st.button('確認答案並產生輪廓',disabled=blocked,type='primary'):st.session_state.profile={'br':round(br),'cap':round(cap),'stock':float(min(br,cap,limit)/100),'capital':a['b5'],'bias':[float(100-score('q'+str(i))) for i in range(8,12)],'answers':dict(a)}; st.success('正式問卷已確認，已更新個人投資輪廓。')
profile=st.session_state.get('profile',{'br':60,'cap':50,'stock':.5,'capital':100000,'bias':[50]*4})
if profile.get('demo_name'):st.sidebar.write('示範投資人：'+profile['demo_name'])
st.sidebar.metric('股票配置上限',f"{profile['stock']:.0%}"); st.sidebar.caption('目前使用示範輪廓' if profile.get('demo') or 'profile' not in st.session_state else '已確認輪廓')
if page in ['首頁','問卷與確認'] and 'profile' in st.session_state and not (page=='問卷與確認' and profile.get('demo')):
 st.metric('風險類型',cfg['types'][min(4,max(0,(int(profile['br'])-1)//20))][0]); st.metric('風險意願',profile['br']); st.metric('財務承受能力',profile['cap']); labels=['風險意願','財務能力','損失趨避','群體資訊敏感度','信心校準需求','情緒影響敏感度']; vals=[profile['br'],profile['cap'],*profile['bias']]; st.plotly_chart(go.Figure(go.Scatterpolar(r=vals+[vals[0]],theta=labels+[labels[0]],fill='toself')).update_layout(polar=dict(radialaxis=dict(range=[0,100])))); st.download_button('下載問卷紀錄',json.dumps(profile,ensure_ascii=False),'profile.json'); from integrated import profile_explain; profile_explain(profile)
if page=='財務健檢':
 st.metric('股票配置上限（研究規則）',f"{profile['stock']:.0%}"); target=st.number_input('目標金額',1,value=200000); years=st.number_input('年數',1,50,5); st.metric('所需年複合報酬（無追加投入）',f"{(target/profile['capital'])**(1/years)-1:.2%}");st.caption('此為達標所需報酬，不是預測；若要求過高，可延長期限或調整目標。')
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
 st.caption('此頁獨立情境試算；真實歷史績效請使用回測與交易頁。')

if page=='互動投資儀表板':
 dashboard(None,profile,{})
 st.stop()
from integrated import render, ANALYSIS_PAGES, explain, profile_explain, performance_explain
if page in ANALYSIS_PAGES and page!='互動投資儀表板':
 if page in ['多資產投資偏好','互動投資儀表板'] or not st.sidebar.checkbox('原五股研究對照模式',value=False,key='legacy_mode'):
  render(page,profile,DEMOS,PERSONA_RULES)
  st.stop()
if page in ['市場展望','投資組合','BL 實驗室']:
 mu,cov,prior,view,post=estimate(p.iloc[-757:]); st.caption(f'資料截至 {p.index[-1].date()}，不是即時行情')
 if page=='市場展望':st.dataframe(pd.DataFrame({'年化歷史平均':mu,'年化波動':np.sqrt(np.diag(cov)),'動能情境':view},index=p.columns));history_line(p/p.iloc[0],"歷史相對走勢");st.caption('曲線以首日為1，方便比較歷史相對走勢，不代表未來表現。')
 if page=='投資組合':
  st.header('投資組合研究與個人配置')
  rng=np.random.default_rng(42); w=rng.dirichlet(np.ones(len(mu)),10000); df=pd.DataFrame({'風險':np.sqrt(np.einsum('ij,jk,ik->i',w,cov,w)),'報酬':w@mu}); fig=px.scatter(df,x='風險',y='報酬',opacity=.25)
  frontier=np.array([weights(mu,cov,d) for d in np.geomspace(.01,10000,80)]); fig.add_scatter(x=np.sqrt(np.einsum('ij,jk,ik->i',frontier,cov,frontier)),y=frontier@mu,name='近似效率前緣')
  mvp=weights(np.zeros(len(mu)),cov,1); best=w[np.argmax((w@mu-.01)/df['風險'].values)]; d=10-8*min(profile['br'],profile['cap'])/100; personal=weights(mu,cov,d)*profile['stock']
  for label,z,cash in [('MVP',mvp,0),('最高模擬 Sharpe',best,0),('個人 MVO（含現金）',personal,1-profile['stock'])]:
   fig.add_scatter(x=[np.sqrt(z@cov@z)],y=[z@mu],mode='markers',marker=dict(size=13),name=label)
  fig.update_layout(xaxis_tickformat='.0%',yaxis_tickformat='.0%',xaxis_title='年化波動率',yaxis_title='年化歷史平均報酬',legend=dict(orientation='h',y=-.24,x=0),margin=dict(b=125),height=620);st.plotly_chart(fig,use_container_width=True)
  st.caption('股票散點不含現金；個人配置包含零報酬現金。最高 Sharpe 為隨機樣本近似值（參考無風險利率1%）。')
  allocation=pd.Series([*personal,1-profile['stock']],index=[*p.columns,'現金']);st.plotly_chart(px.pie(names=allocation.index,values=allocation.values,hole=.5,title='個人 MVO 整體配置'));st.dataframe(pd.DataFrame({'MVP':mvp,'最高模擬 Sharpe':best,'個人股票權重':personal},index=p.columns).style.format('{:.2%}'));st.caption('現金不參與股票風險，股票比例依風險意願及財務能力限制。');st.write(f'本輪廓配置：股票 {profile["stock"]:.0%}、現金 {1-profile["stock"]:.0%}。歷史平均報酬不代表未來。')
  st.subheader('相關係數');st.dataframe(p.iloc[-757:].pct_change().corr().style.format('{:.3f}'));st.subheader('年化共變異數');st.dataframe(pd.DataFrame(cov,index=p.columns,columns=p.columns).style.format('{:.4f}'))
 if page=='BL 實驗室':
  st.header('Black-Litterman 投資觀點')
  c=st.slider('整體觀點信心',0.,.99,.5); individual=st.checkbox('設定個別股票信心'); confidence=np.array([st.slider(str(asset),0.,.99,c,key='conf_'+asset) for asset in p.columns]) if individual else c
  mu,cov,prior,view,post=estimate(p.iloc[-757:],confidence);d=10-8*min(profile['br'],profile['cap'])/100; m=weights(mu,cov,d); b=weights(post,cov,d)
  st.caption('動能觀點以均衡先驗為中心，透過 tanh 平滑限制偏離幅度為15個百分點，避免所有股票被硬截斷在相同上限。觀點是超額報酬情境，非預測保證。')
  st.dataframe(pd.DataFrame({'歷史平均':mu,'先驗超額':prior,'動能觀點':view,'後驗超額':post,'MVO':m,'BL':b},index=p.columns).style.format('{:.2%}'))
  alloc=pd.DataFrame({'MVO':[*m*profile['stock'],1-profile['stock']],'BL':[*b*profile['stock'],1-profile['stock']]},index=[*p.columns,'現金']);st.plotly_chart(px.bar(alloc.reset_index().melt(id_vars='index',var_name='策略',value_name='權重'),x='index',y='權重',color='策略',barmode='group',labels={'index':'資產'}).update_yaxes(tickformat='.0%'),use_container_width=True);st.dataframe(alloc.style.format('{:.2%}'));st.caption('兩種策略各自合計100%；並列比較，不將權重相加。');st.caption('上表為包含現金的總資產權重。此頁個別信心僅供靜態實驗；回測使用固定0.5信心。')
if page in ['回測與交易','投資人情境分析']:
 start=st.date_input('起始',pd.Timestamp('2023-01-01'));end=st.date_input('結束',p.index[-1]);capital=st.number_input('本金',1,value=int(profile['capital']));fee=st.selectbox('單邊成本（bps）',[0,10,25],index=1)/10000;freq=st.selectbox('再平衡',['Monthly','Quarterly','Hold']); benchmark=st.selectbox('基準',['等權重股票指數',*p.columns]); bench=(1+p.pct_change().fillna(0).mean(axis=1)).cumprod() if benchmark=='等權重股票指數' else p[benchmark]; profiles=[(name,DEMOS[name][2],10-8*min(DEMOS[name][:2])/100) for name in st.multiselect('比較投資人情境（相同本金）',list(DEMOS),default=['退休資產管理型','趨勢策略型','積極成長型'],max_selections=4)] if page=='投資人情境分析' else [('個人',profile['stock'],10-8*min(profile['br'],profile['cap'])/100)]
 if not profiles: st.info('請至少選擇一位客戶。'); st.stop()
 if start>end: st.error('起始日不得晚於結束日'); st.stop()
 if end>p.index[-1].date() or start<p.index[253].date(): st.error('請選擇資料可用期間：'+str(p.index[253].date())+' 至 '+str(p.index[-1].date())); st.stop()
 if (end-start).days<7: st.error('請至少選擇一週期間。'); st.stop()
 signature=(str(start),str(end),capital,fee,freq,benchmark,tuple(profiles))
 st.caption(f'本次設定：本金 NT$ {capital:,}｜單邊成本 {fee:.2%}｜{freq}｜基準 {benchmark}')
 for name,stock,d in profiles: st.write(f'{name}：股票 {stock:.0%}／現金 {1-stock:.0%}；風險厭惡係數 {d:.2f}')
 if st.button('執行回測'):
  curves={}; results=[]; downloads=[]
  for name,stock,d in profiles:
   for model in ['MVO','BL','Equal']:
    v,t,g=simulate(p,start,end,capital,fee,stock,d,model,freq);key=name+' '+model;curves[key]=v.value;results.append({'策略':key,**metrics(v,capital,bench),'對帳最大誤差':verify(p,v,t,capital)});downloads.append((key,t.assign(side=np.where(t.units>0,'BUY','SELL'),quantity=t.units.abs(),gross_amount=t.units.abs()*t.price).to_csv(index=False),g.to_csv(index=False)))
  st.session_state['backtest_'+page]=(curves,results,downloads,capital,signature)
 if 'backtest_'+page in st.session_state:
  saved=st.session_state['backtest_'+page]
  if len(saved)!=5 or saved[4]!=signature:
   st.warning('設定或投資人輪廓已變更，請重新執行回測。'); st.stop()
  curves,results,downloads,capital,run_settings=saved
  st.caption(f'結果期間：{run_settings[0]} 至 {run_settings[1]}｜本金 NT$ {capital:,}｜基準 {run_settings[5]}')
  st.download_button('下載回測設定 JSON',json.dumps(run_settings,ensure_ascii=False),'backtest_settings.json')
  st.caption('以下為上次執行結果；修改參數後請重新執行。')
  for key,t,g in downloads:
   st.download_button(key+' 交易 CSV',t,key+'_trades.csv');st.download_button(key+' 目標 CSV',g,key+'_targets.csv')
  wealth=pd.DataFrame(curves); st.subheader('資產淨值'); history_line(wealth,'資產淨值（元）'); st.subheader('歷史回撤'); history_line(wealth/wealth.cummax().clip(lower=capital)-1,'歷史回撤',percent=True); result=pd.DataFrame(results); performance_explain(result); st.dataframe(result.style.format({**{k:'{:.2%}' for k in ['Return','CAGR','Vol','Drawdown','Alpha','TrackingError']},**{k:'{:.3f}' for k in ['Sharpe','Beta','InformationRatio']},'對帳最大誤差':'{:.8f}'})); st.write('本次累積報酬最高：'+str(result.loc[result.Return.idxmax(),'策略'])+'；歷史績效不代表未來。'); st.caption('CAGR：年化報酬；Vol：年化波動；Sharpe：每單位風險的超額報酬；Drawdown：最大回撤；Alpha、Beta：相對基準的超額績效與敏感度。'); import io; choice=st.selectbox('預覽交易紀錄',[x[0] for x in downloads]); st.dataframe(pd.read_csv(io.StringIO(next(x[1] for x in downloads if x[0]==choice))).assign(方向=lambda x:np.where(x.units>0,'買入','賣出')).tail(50));st.download_button('每日淨值',pd.DataFrame(curves).to_csv(),'wealth.csv');st.download_button('績效',pd.DataFrame(results).to_csv(index=False),'metrics.csv')
if page=='行為教練':
 shock=st.slider('股票假設跌幅',0,100,30);st.metric('情境損失',f"NT$ {profile['capital']*profile['stock']*shock/100:,.0f}");st.bar_chart(pd.Series(profile['bias'],index=['損失趨避','群體資訊敏感度','信心校準需求','情緒影響敏感度']));note=st.text_area('投資理由與重新評估條件');st.download_button('下載決策備忘錄',note,'journal.txt');st.caption('壓力測試是假設股票同步下跌、現金不變的情境，並非最大可能損失。')

if page=='進階策略研究':
 st.header('行為金融 × 自適應策略')
 st.caption('研究假設：行為分數限制模型信心及集中度；市場近20日年化波動超過25%時降低股票曝險至原上限65%。下跌減碼情境：近20日市場跌逾8%時降低股票曝險至25%，訊號解除後恢復。所有訊號僅使用前一交易日以前資料。')
 conf=st.slider('基礎觀點信心',0.,1.,.5,.05)
 bias=profile['bias']; adjusted=conf*(1-.5*max(bias[1],bias[2])/100)
 st.metric('行為修正後信心',f'{adjusted:.1%}',f'{adjusted-conf:+.1%}')
 st.metric('單一股票占股票部位上限',f'{max(1/p.shape[1],1-.65*bias[2]/100):.1%}')
 if st.button('執行四策略比較',type='primary'):
  curves={}; stats={}; logs=[]; capital=profile['capital']; bench=(1+p.pct_change().fillna(0).mean(axis=1)).cumprod()
  for name,opts in [('原始 BL',{}),('行為修正 BL',dict(behavior=bias)),('行為＋市場自適應',dict(behavior=bias,adaptive=True)),('下跌減碼情境',dict(emotion=True))]:
   c,t,w=simulate(p,'2023-01-01',p.index[-1],capital,.001,profile['stock'],10-8*min(profile['br'],profile['cap'])/100,confidence=conf,**opts)
   curves[name]=c.value; stats[name]=metrics(c,capital,bench); logs.append(t.assign(strategy=name)); assert verify(p,c,t,capital)<.001
  st.session_state['advanced_result']=(pd.DataFrame(curves),pd.DataFrame(stats).T,pd.concat(logs))
 if 'advanced_result' in st.session_state:
  c,m,t=st.session_state['advanced_result']; history_line(c,"策略資產淨值"); st.dataframe(m); st.download_button('下載策略交易紀錄',t.to_csv(index=False).encode('utf-8-sig'),'advanced_trades.csv'); st.caption('顯示上次執行結果；變更設定後請重新執行。規則為研究假設，並非已證實有效。')

if page=='目標達成模擬':
 st.header('人生目標達成模擬')
 goal=st.selectbox('目標',['退休','買房','留學','其他']); target=st.number_input('目標金額（NT$）',min_value=1,value=1000000); years=st.slider('期限（年）',1,30,10); monthly=st.number_input('每月投入（NT$）',min_value=0,value=5000)
 if st.button('模擬目標達成機率',type='primary'):
  r=p.pct_change().dropna(); mu,cov,prior,view,post=estimate(p.iloc[-757:]); w=weights(post,cov,10-8*min(profile['br'],profile['cap'])/100)*profile['stock']; daily=r.values@w; monthly_r=pd.Series(daily,index=r.index).resample('MS').apply(lambda x:(1+x).prod()-1).values
  rng=np.random.default_rng(42); draws=rng.choice(monthly_r,size=(3000,years*12)); v=np.full(3000,float(profile['capital'])); paths=[np.quantile(v,[.1,.5,.9])]
  for i in range(years*12):
   v=v*(1+draws[:,i])+monthly; paths.append(np.quantile(v,[.1,.5,.9]))
  st.metric('模擬達標比例',f'{(v>=target).mean():.1%}'); st.line_chart(pd.DataFrame(paths,columns=['第10百分位','中位數','第90百分位']).assign(目標=target)); st.caption('固定權重、歷史月報酬獨立重抽樣3000次；現金報酬0，未計稅費、通膨與未來市場結構變化。模擬比例不是實際成功機率。')

if page=='多資產投資偏好':
 from multi import GROUPS,SECTORS,STOCKS,download,backtest,allocate
 st.header('多資產投資偏好')
 st.caption('60種商品＋現金｜台幣計價｜現金為必要的流動性部位，報酬假設0。')
 chosen=[]
 for i,(group,tickers) in enumerate(GROUPS.items()):
  with st.container(border=True):
   if st.checkbox(group,value=True,key='multi_group_'+str(i)):chosen+=tickers
   st.caption(' · '.join(tickers))
 sectors=st.multiselect('個股產業偏好',list(SECTORS),default=list(SECTORS))
 allowed={t for sector in sectors for t in SECTORS[sector]}
 chosen=[t for t in chosen if t not in STOCKS or t in allowed]
 chosen=st.multiselect('商品池（可個別排除）',chosen,default=chosen)
 limit=st.select_slider('單一商品持有上限',options=[.10,.15,.25],value=.15,format_func=lambda x:f'{x:.0%}')
 st.caption(f'已選 {len(chosen)} 種商品；直接個股同產業上限30%，ETF穿透曝險未計。')
 goal=st.radio('投資目標偏好' ,['綜合配置','資本成長','穩定收益','資產保值','降低波動'])
 st.caption('穩定收益以較高風險厭惡係數代理，並非直接最佳化配息。')
 @st.cache_data(ttl=86400)
 def fetch_multi(tickers):return download(tickers)
 if st.button('取得真實歷史資料並回測',type='primary'):
  st.session_state.pop('multi_result',None)
  try:
   with st.spinner('取得 Yahoo Finance 歷史資料並計算…'):
    if not chosen:raise ValueError('請至少選一種商品')
    full=fetch_multi(tuple(chosen)); prices=full[chosen] if chosen else full.iloc[:,:0]; capital=profile['capital']; delta=10-8*min(profile['br'],profile['cap'])/100
    if not chosen:raise ValueError('請至少選一類商品；純現金報酬假設為0。')
    curves={}; stats=[]; logs=[]; targets=[]
    for label,model,bias,adaptive in [('MVO','MVO',None,False),('BL','BL',None,False),('等權重限制基準','Equal',None,False),('行為自適應 BL','BL',profile['bias'],True)]:
     v,t,w=backtest(prices,'2023-01-01',capital,profile['stock'],delta,model,goal,bias,adaptive,limit); curves[label]=v.value; logs.append(t.assign(strategy=label)); targets.append(w.assign(strategy=label)); stats.append((label,v))
    benchmark=curves['等權重限制基準']; result=pd.DataFrame([{'策略':label,**metrics(v,capital,benchmark)} for label,v in stats]); st.session_state['multi_result']=(pd.DataFrame(curves),result,pd.concat(logs),pd.concat(targets),full,tuple(chosen),goal,capital,repr(profile),limit)
  except Exception as e:st.error('無法完成多資產回測：'+str(e)+'。不使用虛構價格；請稍後重試。')
 if 'multi_result' in st.session_state:
  c,m,t,w,full,old,g,capital,prof,oldlimit=st.session_state['multi_result']
  if old!=tuple(chosen) or g!=goal or prof!=repr(profile) or oldlimit!=limit:st.warning('設定已變更，請重新回測。')
  else:
   st.caption(f'共同交易日：{len(c)}；{c.index[0].date()} 至 {c.index[-1].date()}。每月再平衡。')
   history_line(c,"策略資產淨值"); st.dataframe(m.style.format({k:'{:.2%}' for k in ['Return','CAGR','Vol','Drawdown','Alpha','TrackingError']})); st.dataframe(w.groupby('strategy').tail(1));
   for label,data in [('歷史台幣調整價',full),('交易紀錄',t),('配置權重',w),('績效',m),('每日淨值',c)]:st.download_button('下載'+label,data.to_csv().encode('utf-8-sig'),label+'.csv')
   st.caption('共同收盤日近似成交，非同步實際下單；調整價單位為模擬單位。費率為研究假設，未計換匯價差、海外稅負。既有頁面保留原五股研究。')
