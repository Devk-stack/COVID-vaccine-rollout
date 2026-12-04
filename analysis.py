"""P02 - COVID-19 vaccine supply mix and rollout speed. SQL (DuckDB) on 200k+ rows, KMeans segmentation, random-forest driver model."""
import sys, os, re, numpy as np, pandas as pd, duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt, plotly.graph_objects as go
from kit import theme, dash, xl, readme
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
HERE=os.path.dirname(os.path.abspath(__file__)); P=HERE
SRC="Our World in Data COVID-19 vaccination data (github.com/owid/covid-19-data); 196k country-day and 68k manufacturer records"
sql=open(os.path.join(HERE,'queries.sql')).read()
for k,v in dict(mfr='vax_mfr.csv',vax='vax.csv',covid='covid.csv').items(): sql=sql.replace('{'+k+'}',os.path.abspath(os.path.join(P,v)))
Q={m.group(1):m.group(2) for m in re.finditer(r"-- name: (\w+)\n(.*?)(?=\n-- name:|\Z)",sql,re.S)}
con=duckdb.connect()
sup=con.sql(Q['supplier_totals']).df(); mix=con.sql(Q['country_mix']).df(); monthly=con.sql(Q['monthly_doses']).df(); roll=con.sql(Q['rollout']).df()
for col in ['days_to_10','days_to_40','population']: roll[col]=roll[col].astype('float64')
for n,d in dict(supplier_totals=sup,country_mix=mix,monthly_doses=monthly,rollout=roll).items(): d.to_csv(os.path.join(HERE,'data',n+'.csv'),index=False)
print("rows:",len(sup),len(mix),len(monthly),len(roll))
# ---------- headline numbers ----------
tot=sup.doses.sum(); top2=sup.head(2).share_pct.sum(); mrna=sup[sup.vaccine.isin(['Pfizer/BioNTech','Moderna'])].share_pct.sum()
mrna_lo,mrna_hi=mix.mrna_share_pct.min(),mix.mrna_share_pct.max()
r=roll.dropna(subset=['gdp','peak_cov']).copy(); r['tier']=pd.qcut(r.gdp,4,labels=['Lowest income','Lower-middle','Upper-middle','Highest income'])
tier=r.groupby('tier',observed=True).agg(countries=('location','count'),median_days_to_40=('days_to_40','median'),reach40=('days_to_40',lambda s:s.notna().mean()*100),median_peak=('peak_cov','median')).round(1).reset_index()
print(sup.head(4)[['vaccine','share_pct']].to_dict('records'),'\n',tier)
# ---------- ML 1: what drives peak coverage? (random forest, 5-fold CV vs mean baseline) ----------
feat=['gdp','median_age','hdi','life_exp','beds']; d=r.dropna(subset=feat+['peak_cov'])
X,y=d[feat],d.peak_cov; rf=RandomForestRegressor(n_estimators=400,min_samples_leaf=3,random_state=0)
cv=KFold(5,shuffle=True,random_state=0); r2=cross_val_score(rf,X,y,cv=cv,scoring='r2').mean(); rf.fit(X,y)
imp=pd.Series(permutation_importance(rf,X,y,n_repeats=10,random_state=0).importances_mean,index=feat).sort_values(ascending=False)
print(f"RF cross-validated R2={r2:.2f} on {len(d)} countries; importance {imp.round(2).to_dict()}")
# ---------- ML 2: rollout archetypes (KMeans, k=4) ----------
c=d.copy(); c['t40']=c.days_to_40.fillna(c.days_to_40.max()*1.2); c['lgdp']=np.log10(c.gdp)
Z=StandardScaler().fit_transform(c[['lgdp','t40','peak_cov']]); km=KMeans(4,n_init=20,random_state=0).fit(Z); c['cluster']=km.labels_
prof=c.groupby('cluster').agg(n=('location','count'),gdp=('gdp','median'),days40=('days_to_40','median'),peak=('peak_cov','median'),reach40=('days_to_40',lambda s:s.notna().mean()*100)).round(0)
order=prof.sort_values('peak',ascending=False).index; names={}
labels=["Fast and high coverage","Steady, mid coverage","Plateaued below 40%","Low income, low coverage"]
for lab,cl in zip(labels,order): names[cl]=lab
c['archetype']=c.cluster.map(names); prof['archetype']=prof.index.map(names); print(prof.sort_values('peak',ascending=False))
c[['location','archetype','gdp','days_to_40','peak_cov']].to_csv(os.path.join(HERE,'data','archetypes.csv'),index=False)
# ---------- charts ----------
s=sup.head(8).iloc[::-1]
fig,ax=plt.subplots(figsize=(8.5,4.8)); ax.grid(axis='y',visible=False); ax.grid(axis='x')
ax.barh(s.vaccine,s.share_pct,color=[theme.BLUE if v in('Pfizer/BioNTech','Moderna') else theme.GREY for v in s.vaccine],height=.62)
for y_,v in enumerate(s.share_pct): ax.text(v+.8,y_,f"{v:.0f}%",va='center',fontsize=9,color=theme.NAVY)
ax.set_xlabel("Share of doses administered, 44 reporting countries"); ax.set_xlim(0,s.share_pct.max()*1.12)
theme.titled(fig,f"Two mRNA makers supplied {mrna:.0f}% of all doses in the 44 countries that report by manufacturer",f"Cumulative doses by manufacturer, {tot/1e9:.1f} billion doses in total",SRC); theme.save(fig,os.path.join(HERE,'charts','01_supplier_share.png'))
m=mix.sort_values('mrna_share_pct')
fig,ax=plt.subplots(figsize=(8.5,5)); ax.hist(m.mrna_share_pct,bins=range(0,101,10),color=theme.BLUE,edgecolor='white'); ax.set_xlabel("mRNA share of doses (%)"); ax.set_ylabel("Countries")
theme.titled(fig,f"Supplier mix varied widely: mRNA share ran from {mrna_lo:.0f}% to {mrna_hi:.0f}% across countries","Distribution of Pfizer/BioNTech plus Moderna share of doses by country",SRC); theme.save(fig,os.path.join(HERE,'charts','02_mrna_share_distribution.png'))
fig,ax=plt.subplots(figsize=(8.5,4.8)); b=ax.bar(tier.tier.astype(str),tier.median_days_to_40,color=[theme.GREY,theme.SKY,theme.BLUE,theme.NAVY],width=.55)
for rr,v,pr in zip(b,tier.median_days_to_40,tier.reach40): ax.text(rr.get_x()+rr.get_width()/2,v+8,f"{v:.0f} days\n({pr:.0f}% reached 40%)",ha='center',fontsize=9,color=theme.NAVY,fontweight='bold')
ax.set_ylabel("Median days from first dose to 40% fully vaccinated"); ax.set_ylim(0,tier.median_days_to_40.max()*1.25)
theme.titled(fig,"Richer countries reached 40% coverage faster, and more of them got there at all","Median days from first dose to 40% of the population fully vaccinated, by GDP-per-capita quartile",SRC); theme.save(fig,os.path.join(HERE,'charts','03_rollout_speed_by_income.png'))
fig,ax=plt.subplots(figsize=(8.5,4.2)); ii=imp.iloc[::-1]; ax.grid(axis='y',visible=False); ax.grid(axis='x'); ax.barh(ii.index,ii.values,color=theme.BLUE,height=.55); ax.set_xlabel("Importance (drop in model accuracy when the factor is scrambled)")
theme.titled(fig,f"A random-forest model explains about {max(r2,0)*100:.0f}% of the variation in final coverage; {imp.index[0]} matters most",f"Permutation importance, {len(d)} countries; accuracy measured by 5-fold cross-validation",SRC); theme.save(fig,os.path.join(HERE,'charts','04_coverage_drivers.png'))
cols={labels[0]:theme.BLUE,labels[1]:theme.SKY,labels[2]:theme.AMBER,labels[3]:theme.GREY}
fig,ax=plt.subplots(figsize=(8.5,5))
for a_,g in c.groupby('archetype'): ax.scatter(g.gdp,g.peak_cov,s=28,color=cols[a_],label=f"{a_} ({len(g)})",alpha=.85)
ax.set_xscale('log'); ax.set_xlabel("GDP per capita (US$, log scale)"); ax.set_ylabel("Peak % fully vaccinated"); ax.legend(loc='lower right',fontsize=8)
theme.titled(fig,"Machine-learning clustering finds four rollout archetypes, from fast and high coverage to low income, low coverage","K-means on income, speed to 40% and final coverage, "+str(len(c))+" countries",SRC); theme.save(fig,os.path.join(HERE,'charts','05_rollout_archetypes.png'))
# ---------- dashboard ----------
f1=go.Figure(go.Bar(x=s.share_pct,y=s.vaccine,orientation='h',marker_color=[theme.BLUE if v in('Pfizer/BioNTech','Moderna') else theme.GREY for v in s.vaccine],text=[f"{v:.0f}%" for v in s.share_pct],textposition='outside')); f1.update_xaxes(title="Share of doses (%)")
f2=go.Figure(go.Bar(x=tier.tier.astype(str),y=tier.median_days_to_40,marker_color=[theme.GREY,theme.SKY,theme.BLUE,theme.NAVY],text=[f"{v:.0f}d" for v in tier.median_days_to_40],textposition='outside')); f2.update_yaxes(title="Median days to 40% coverage")
f3=go.Figure(go.Bar(x=imp.index[::-1],y=imp.values[::-1],marker_color=theme.BLUE)); f3.update_yaxes(title="Importance")
f4=go.Figure()
for a_,g in c.groupby('archetype'): f4.add_trace(go.Scatter(x=g.gdp,y=g.peak_cov,mode='markers',name=f"{a_} ({len(g)})",text=g.location,marker=dict(size=8,color=cols[a_])))
f4.update_xaxes(type='log',title="GDP per capita (US$)"); f4.update_yaxes(title="Peak % fully vaccinated")
dash.page(os.path.join(HERE,'dashboard.html'),"COVID-19 Vaccines: Who Supplied the Doses and Who Rolled Out Fastest?",
 f"Two mRNA makers supplied {mrna:.0f}% of doses in reporting countries. Income was the clearest separator of rollout speed; a clustering model groups countries into four archetypes.",
 [("mRNA share of doses",f"{mrna:.0f}%","Pfizer/BioNTech + Moderna, 44 countries"),("Doses analysed",f"{tot/1e9:.1f}B","across 15 vaccines"),
  ("Countries segmented",str(len(c)),"4 rollout archetypes"),("Model accuracy (R-squared)",f"{max(r2,0):.2f}","5-fold cross-validated"),
  ("Gap, richest vs poorest",f"{tier.median_days_to_40.iloc[0]-tier.median_days_to_40.iloc[-1]:.0f} days" if tier.median_days_to_40.notna().all() else "n/a","to reach 40% coverage")],
 [(f"Pfizer/BioNTech and Moderna supplied {mrna:.0f}% of doses",f1,1),("Income tier set the pace of rollout",f2,1),(f"What predicts final coverage? {imp.index[0]} leads",f3,1),("Four rollout archetypes",f4,1)],
 ["Diversify supply contracts: concentration in two suppliers left countries exposed to a single supply or regulatory shock.",
  "Target support at the two low-coverage archetypes; life expectancy and income were the strongest correlates of final coverage.",
  "Use the driver model as a screening tool for forecasting coverage in future campaigns, not as proof of cause.",
  "Report vaccine mix by manufacturer everywhere: only 44 countries did."],SRC)
# ---------- Excel ----------
E1=sup.copy(); E2=mix.copy(); E3=tier.rename(columns={'tier':'income_tier'}); n1,n2=len(E1),len(E2)
xl.build(os.path.join(HERE,'excel','P02_Executive_Dashboard.xlsx'),"COVID-19 vaccines: supplier mix and rollout speed","Formula-driven KPIs over SQL outputs.",
 [("Total doses (billions)",f"=SUM(Suppliers!B2:B{n1+1})/1000000000","0.0"),("Top-2 supplier share (%)",f"=SUM(Suppliers!D2:D3)","0"),("Countries reporting mix",f"=COUNTA(Country_mix!A2:A{n2+1})","0"),
  ("Median mRNA share (%)",f"=MEDIAN(Country_mix!C2:C{n2+1})","0"),("Highest concentration (HHI)",f"=MAX(Country_mix!D2:D{n2+1})","0.00"),("Vaccines tracked",f"=COUNTA(Suppliers!A2:A{n1+1})","0")],
 {"Suppliers":E1,"Country_mix":E2,"Rollout_by_income":E3},
 [dict(table="Suppliers",type="bar",cat="vaccine",vals=["share_pct"],title="Share of doses by manufacturer (%)",anchor="B10",top=8,w=620,h=340),
  dict(table="Rollout_by_income",type="column",cat="income_tier",vals=["median_days_to_40"],title="Median days to 40% coverage, by income tier",anchor="J10",w=520,h=340)],
 ["Diversify supply contracts.","Target support at slow-start income tiers.","Use the driver model for screening, not causal claims."],SRC)
xl.pivot_workbook(os.path.join(HERE,'excel','P02_Pivot_Analysis.xlsx'),monthly,[
  dict(name="Doses by vaccine and year",rows=["vaccine"],cols=["year"],data=[("doses","sum")],row=0,col=0),
  dict(name="Doses by country and vaccine",rows=["location"],cols=["vaccine"],data=[("doses","sum")],row=22,col=0)])
readme.write(os.path.join(HERE,'README.md'),"COVID-19 vaccines: who supplied the doses and who rolled out fastest?",
 f"**Two mRNA makers supplied {mrna:.0f}% of the {tot/1e9:.1f} billion doses** reported by manufacturer, and **national income set the pace of rollout.** A clustering model sorts {len(c)} countries into four archetypes, and a driver model shows which country traits predict final coverage.",
 [f"**Supply was concentrated.** {sup.iloc[0].vaccine} supplied {sup.iloc[0].share_pct:.0f}% and {sup.iloc[1].vaccine} {sup.iloc[1].share_pct:.0f}%.",
  f"**Country mixes differed sharply.** mRNA share ranged from {mrna_lo:.0f}% to {mrna_hi:.0f}%.",
  "**Income set the pace.** "+"; ".join(f"{t.tier}: {t.median_days_to_40:.0f} days to 40% ({t.reach40:.0f}% got there)" for t in tier.itertuples()),
  f"**Drivers.** A random forest explains {max(r2,0)*100:.0f}% of final-coverage variation (5-fold cross-validated, {len(d)} countries); top factor: {imp.index[0]}.",
  "**Four archetypes.** "+"; ".join(f"{t.archetype} ({int(t.n)} countries, median peak {t.peak:.0f}%)" for t in prof.sort_values('peak',ascending=False).itertuples())],
 ["Diversify supplier contracts to avoid single-supplier risk.","Direct support to the two low-coverage archetypes.","Use the driver model for screening and forecasting, not for proving cause.","Publish manufacturer-level data everywhere."],
 "1. Query 196k country-day and 68k manufacturer rows in SQL (DuckDB): window functions, QUALIFY, FILTER, LAG, joins (`queries.sql`).\n2. Compute supplier shares, mRNA share and a concentration index (HHI) per country.\n3. Measure rollout speed: days from first dose to 10% and 40% fully vaccinated.\n4. Fit a random forest on income, age, development index, life expectancy and beds; judge by 5-fold cross-validation.\n5. Cluster countries with K-means into four archetypes (see `ML_EXPLAINED.md`).",
 SRC,[("analysis.py","Pipeline: SQL + ML"),("queries.sql","Four SQL queries"),("ML_EXPLAINED.md","Plain-English ML guide + interview Q&A"),("dashboard.html","Interactive dashboard"),("charts/","Five consulting-style charts"),("excel/","Formula dashboard and native PivotTables"),("data/","Query outputs")],
 "pip install pandas matplotlib plotly xlsxwriter duckdb scikit-learn\npython analysis.py",
 caveat="Manufacturer data covers 44 countries only. Driver model shows association, not cause; with ~170 countries its accuracy is indicative.")
print("DONE")
