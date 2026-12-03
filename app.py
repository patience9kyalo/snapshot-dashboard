import pandas as pd
import pycountry
import numpy as np
import streamlit as st
import base64
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

df = pd.read_csv('data/country_wise_latest.csv')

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

df['iso3'] = df['Country/Region'].map(to_iso3)
df['log_confirmed'] = np.log1p(df['Confirmed'])

def build_features(df, include_momentum=False, include_region=True):
    x = pd.DataFrame(index=df.index)
    for c in ['Confirmed', 'Deaths', 'Recovered', 'Active']:
        x['log' + c] = np.log1p(df[c])
    x['Deaths / 100 Cases'] = df['Deaths / 100 Cases']
    x['Recovered / 100 Cases'] = df['Recovered / 100 Cases']
    x['Active share'] = df['Active'] / df['Confirmed'].clip(lower=1)
    if include_momentum:
        for c in ['New cases', 'New deaths', 'New recovered']:
            x['log' + c] = np.log1p(df[c])
        x['New cases / Confirmed'] = df['New cases'] / df['Confirmed'].clip(lower=1)
    if include_region:
        x = x.join(pd.get_dummies(df['WHO Region'], prefix='Region', dtype=float))
    return x

x = build_features(df, include_region=False)
xs = StandardScaler().fit_transform(x)
km = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = km.fit_predict(xs)
print(f"Silhouette score: {silhouette_score(xs, labels)}")
coord = PCA(n_components=2).fit_transform(xs)

threshold = df['1 week % increase'].quantile(2/3)
y = (df['1 week % increase'] >= threshold).astype(int)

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

proba = cross_val_predict(model, x, y, cv=cv, method='predict_proba')[:, 1]
lr_model = models['Logistic regression']
lr_model.fit(x, y)
coef = pd.Series(lr_model.named_steps['clf'].coef_[0], index=x.columns)
print('\nTop Logistic Regression Coefficients:')
print(coef.sort_values(ascending=False))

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
            background-image: linear-gradient(rgba(0, 0, 0, 0.65), rgba(0, 0, 0, 0.65)), url("data:image/jpeg;base64,{encoded}");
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

def rate_charts(data, column, n=10):
    top = data.nlargest(n, column).sort_values(column)
    st.plotly_chart(px.bar(top, x=column, y='Country/Region', color='WHO Region', orientation='h', title=f'Top {n} countries: {column}'), width='stretch')
    st.plotly_chart(px.box(data, x='WHO Region', y=column, points='all', hover_name='Country/Region', title=f'{column} by WHO region'), width='stretch')

tab_overview, tab_map, tab_death, tab_recovery, tab_growth, tab_profile, tab_groups = st.tabs([
    'Overview', 'World Map', 'Death Rate', 'Recovery Rate', 'Weekly Growth', 'Country Profile', 'Country Groups'
])

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Confirmed', f"{view['Confirmed'].sum():,}")
    c2.metric('Deaths', f"{view['Deaths'].sum():,}")
    c3.metric('Recovered', f"{view['Recovered'].sum():,}")
    c4.metric('Active', f"{view['Active'].sum():,}")
    total = view['Confirmed'].sum()
    r1, r2 = st.columns(2)
    r1.metric('Deaths / 100 cases', f"{view['Deaths'].sum() / total * 100:.2f}")
    r2.metric('Recovered / 100 cases', f"{view['Recovered'].sum() / total * 100:.2f}")

with tab_map:
    metric = st.selectbox('Map metric', ['Confirmed', 'Deaths', 'Recovered', 'Active', 'New cases', 'New deaths', 'New recovered', 'Deaths / 100 Cases', 'Recovered / 100 Cases', '1 week % increase'])
    use_log = st.checkbox('Log colour', value=True)
    mapped = view.dropna(subset=['iso3']).copy()
    if use_log:
        mapped['Colour value'] = np.log10(mapped[metric].clip(lower=0) + 1)
    else:
        mapped['Colour value'] = mapped[metric]
    fig = px.choropleth(mapped, locations='iso3', color='Colour value', hover_name='Country/Region', hover_data={'iso3': False, 'Colour value': False, metric: ':,.2f'}, color_continuous_scale='Greens')
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width='stretch')

with tab_death:
    st.subheader('Deaths per 100 confirmed cases')
    rate_charts(view, 'Deaths / 100 Cases')

with tab_recovery:
    st.subheader('Recoveries per 100 confirmed cases')
    rate_charts(view, 'Recovered / 100 Cases')

with tab_growth:
    st.subheader('Weekly increase in confirmed cases (%)')
    rate_charts(view, '1 week % increase')

with tab_profile:
    country = st.selectbox('Choose a country', sorted(df['Country/Region']))
    cols = ['Deaths / 100 Cases', 'Recovered / 100 Cases', '1 week % increase']
    region = df.loc[df['Country/Region'] == country, 'WHO Region'].iloc[0]
    st.write(f'{country} is in the WHO region: **{region}**')
    comparison = pd.DataFrame({
        country: df.loc[df['Country/Region'] == country, cols].iloc[0].astype(float),
        f'{region} median': df.loc[df['WHO Region'] == region, cols].median(),
    })
    st.dataframe(comparison.round(2))

with tab_groups:
    k = st.slider('Number of groups (k)', 2, 6, 3)
    labels, sil = cluster_countries(df, k)
    st.metric('Silhouette score', f'{sil:.2f}')
    grouped = df.assign(Cluster=labels.astype(str))
    st.dataframe(grouped.groupby('Cluster')[['Confirmed', 'Deaths', 'Recovered', 'Active'] + cols].median().round(1))

import plotly.express as px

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
