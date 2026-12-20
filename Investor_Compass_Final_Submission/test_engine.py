from engine import *
from pathlib import Path
p=pd.read_csv(Path(__file__).with_name('adjusted_close_prices.csv'),index_col=0,parse_dates=True)
for model in ['MVO','BL','Equal']:
 for stock in [0,.5,1]:
  v,t,g=simulate(p,'2023-01-01','2025-12-31',100000,.001,stock,6,model)
  assert verify(p,v,t,100000)<1e-6
  assert (v.cash>=-1e-6).all()
  assert np.allclose(g.iloc[:,1:].sum(axis=1),1)
print('PASS: nine scenarios, ledger reconciliation and cash/weight constraints')
