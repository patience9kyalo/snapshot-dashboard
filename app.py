
import pandas as pd
import pycountry


df = pd.read_csv('data/country_wise_latest.csv')

# failed_countries = []
# for name in df['Country/Region'].unique():
#     try:
#         pycountry.countries.lookup(name)
#     except LookupError:
#         failed_countries.append(name)
# print(f"Failed to find the following countries: {failed_countries}")

ISO_FIXES = {
    'Brunei': 'BRN',
    'Burma': 'MMR',
    'Congo (Brazzaville)': 'COG',
    'Congo (Kinshasa)': 'COD',
    'Cote d\'Ivoire': 'CIV',
    'Holy See': 'VAT',
    'Kosovo': 'XKX',
    'Russia': 'RUS',
    'Taiwan*': 'TWN',
    'Turkey': 'TUR',
    'West Bank and Gaza': 'PSE',
}

def to_iso3(name):
    if name in ISO_FIXES:
        return ISO_FIXES[name]
    try:
        return pycountry.countries.lookup(name).alpha_3
    except LookupError:
        return None
    
df['iso3'] = df['Country/Region'].map(to_iso3) #applies the map function to every row of the column.

import numpy as np
df['log_confirmed'] = np.log1p(df['Confirmed']) 

def build_features(df, include_momentum=False, include_region=True):
    x = pd.DataFrame(index=df.index)

    for c in ['Confirmed', 'Deaths', 'Recovered', 'Active']:
        x['log'+ c] = np.log1p(df[c])

    x['Deaths / 100 Cases'] = df['Deaths / 100 Cases']
    x['Recovered / 100 Cases'] = df['Recovered / 100 Cases']
    x['Active share'] = df['Active'] / df['Confirmed'].clip(lower=1)

    if include_momentum:
        for c in ['New cases', 'New deaths', 'New recovered']:
            x['log' + c] = np.log1p(df[c])
        x['New cases / Confirmed'] = df['New cases'] / df['Confirmed'].clip(lower=1)

    if include_region:
        x = x.join(pd.get_dummies(df['WHO Region'], prefix='Region',dtype=float))

    return x

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

x = build_features(df, include_region=False)
xs = StandardScaler().fit_transform(x)

km = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = km.fit_predict(xs)

print(f"Silhouette score: {silhouette_score(xs, labels)}")
coord = PCA(n_components=2).fit_transform(xs)

threshold = df ['1 week % increase'].quantile(2/3)
y = (df['1 week % increase'] >= threshold).astype(int)

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

x = build_features(df)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Baseline': DummyClassifier(strategy='most_frequent'),
    'Logistic regression': Pipeline([('scale', StandardScaler()), ('clf', LogisticRegression(max_iter=1000))]),
    'SVM': Pipeline([('scale', StandardScaler()), ('clf', SVC())]),
    'Random forest': RandomForestClassifier(n_estimators=300, random_state=42),
}

for name, model in models.items():
    acc = cross_val_score(model, x, y, cv=cv, scoring='accuracy')
    f1 = cross_val_score(model, x, y, cv=cv, scoring='f1')
    print(name, acc.mean().round(2), f1.mean().round(2))

from sklearn.model_selection import cross_val_predict
proba = cross_val_predict(model, x, y, cv=cv, method='predict_proba')[:, 1]

lr_model = models['Logistic regression']
lr_model.fit(x, y)
coef = pd.Series(lr_model.named_steps['clf'].coef_[0], index=x.columns)
print('\nTop Logistic Regression Coefficients:')
print(coef.sort_values(ascending=False))

import streamlit as st
import base64

st.set_page_config(page_title='COVID-19 Global Snapshot Dashboard', layout='wide')
st.title('COVID-19 Global Snapshot Dashboard')
st.caption('Snapshot of 187 countries: explore, compare and cluster outbreak data.')

@st.cache_data

def load_image_b64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode()

def set_background(image_path):
    encoded = load_image_b64(image_path)
    st.markdown(
        f'''
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(0, 0, 0, 0.65), rgba(0, 0, 0, 0.65)),
                              url("data:image/jpeg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        ''',
        unsafe_allow_html=True,
    )

set_background('assets/bg.jpg')

def cluster_countries(df, k):
    xs = StandardScaler().fit_transform(build_features(df, include_region=False))
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(xs)
    return labels, silhouette_score(xs, labels)

regions = sorted(df['WHO Region'].unique())
picked = st.sidebar.multiselect('WHO Region', regions, default=regions)
view = df[df['WHO Region'].isin(picked)]

if view.empty:
    st.warning('No countries selected. Please select at least one WHO region.')
    st.stop()

tab_1, tab_2, tab_3, tab_4, tab_5, tab_6, tab_7 = st.tabs(['Overview', 'Country profiles', 'Trends', 'Maps', 'Deaths over 100 cases', 'Recovered over 100 cases', 'Clustering'])

with tab_1:
    st.metric('Confirmed', f"{view['Confirmed'].sum():,}")

with tab_2:
    st.metric('Deaths', f"{view['Deaths'].sum():,}")

with tab_3:
    st.metric('Recovered', f"{view['Recovered'].sum():,}")

with tab_4:
    st.metric('Active', f"{view['Active'].sum():,}")

with tab_5:
    st.metric('Deaths / 100 Cases', f"{view['Deaths / 100 Cases'].mean():.2f}%")

with tab_6:
    st.metric('Recovered / 100 Cases', f"{view['Recovered / 100 Cases'].mean():.2f}%")

with tab_7:
    labels, sil = cluster_countries(df, 3)
    st.metric('Silhouette score', f'{sil:.2f}')

import plotly.express as px

metric = st.selectbox('Map metric', ['Confirmed', 'Deaths', 'Recovered', 'Active',
                                     'New cases', 'New deaths', 'New recovered',
                                     'Deaths / 100 Cases', 'Recovered / 100 Cases',
                                     '1 week % increase'])
use_log = st.checkbox('Log colour scale', value=True)

mapped = view.dropna(subset=['iso3']).copy()
if use_log:
    mapped['Colour value'] = np.log10(mapped[metric].clip(lower=0) + 1)
else:
    mapped['Colour value'] = mapped[metric]

fig = px.choropleth(mapped, locations='iso3', color='Colour value',
                    hover_name='Country/Region',
                    hover_data={'iso3': False, 'Colour value': False, metric: ':,.2f'},
                    color_continuous_scale='Greens')
fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig, width='stretch')
