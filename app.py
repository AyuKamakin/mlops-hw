import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp

st.title('Airbnb London price predictions')

base_file=st.file_uploader('base csv',type='csv')
new_file=st.file_uploader('new csv',type='csv')

base=pd.read_csv(base_file if base_file else 'examples/base.csv')
new=pd.read_csv(new_file if new_file else 'examples/new.csv')
base['sample']='base'
new['sample']='new'
both=pd.concat([base,new])

st.write('base size:',len(base),'new size:',len(new))
st.dataframe(both.groupby('sample')['prediction'].describe())

fig=plt.figure(figsize=(8,4))
sns.histplot(data=both[both['prediction']<both['prediction'].quantile(0.99)],x='prediction',hue='sample',stat='density',common_norm=False)
st.pyplot(fig)

fig2=plt.figure(figsize=(8,4))
sns.boxplot(data=both,x='sample',y='prediction',showfliers=False)
st.pyplot(fig2)

ks=ks_2samp(base['prediction'],new['prediction'])
st.write('mean diff:', round(new['prediction'].mean()-base['prediction'].mean(), 2))
st.write('median diff:',round(new['prediction'].median()-base['prediction'].median(),2))
st.write('ks test p-value:', round(ks.pvalue,3))
if ks.pvalue<0.05:
    st.write('distributions are different')
else:
    st.write('no big difference between distributions')
