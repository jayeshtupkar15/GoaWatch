"""GoaWatch review app (Streamlit).

    streamlit run app/main.py

Anyone can browse the map, the before/after images, the cited rules and the drafts.
Running the agents or recording a decision needs the reviewer password (REVIEWER_PASSWORD).
Secrets come from .env locally, or from the Streamlit Cloud "Secrets" box when hosted.
"""
import math
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title='GoaWatch', page_icon='🛰️', layout='wide')

try:                                        # Streamlit Cloud secrets -> environment (before agents import)
    for k, v in st.secrets.items():
        if isinstance(v, (str, int, float)):
            os.environ.setdefault(k, str(v))
except Exception:  # noqa: BLE001 — no secrets file locally: .env is used instead
    pass

import folium  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from agents import service  # noqa: E402
from agents.graph import ZONE_LABEL  # noqa: E402

CENTER = (15.540, 73.762)
STATUS = {   # key -> (label, colour)
    'awaiting_approval': ('Waiting for review', '#d1495b'),
    'refused': ('Refused: not enough evidence', '#edae49'),
    'dropped': ('Outside protected zones', '#8d99ae'),
    'approved': ('Approved by reviewer', '#2e933c'),
    'edited': ('Edited + approved', '#2e933c'),
    'rejected': ('Rejected by reviewer', '#3d3d3d'),
    'new': ('Not processed yet', '#bbbbbb'),
}
ZONE_STYLE = {'NDZ_200m': '#e63946', 'HTL_50m': '#9d0208', 'CRZ_500m': '#f4a261',
              'water_buffer_50m': '#4895ef', 'paddy': '#52b788', 'wetland': '#2a9d8f'}
ZONE_NAME = {'NDZ_200m': 'No Development Zone (~200 m from HTL)', 'HTL_50m': '~50 m from HTL',
             'CRZ_500m': 'CRZ (~500 m from HTL)', 'water_buffer_50m': '~50 m from creek / river',
             'paddy': 'Paddy / farmland (OSM)', 'wetland': 'Wetland (OSM)'}


def status_key(p):
    s, o = p.get('case_status'), p.get('outcome')
    if s in ('approved', 'edited', 'rejected'):
        return s
    if o == 'insufficient_evidence':
        return 'refused'
    if s == 'awaiting_approval':
        return 'awaiting_approval'
    return 'dropped' if o == 'dropped' else 'new'


# ------------------------------------------------------------------ data (cached)
@st.cache_data(ttl=120, show_spinner=False)
def load_changes():
    return service.changes_geojson()


@st.cache_data(ttl=3600, show_spinner=False)
def load_zones():
    return service.zones_geojson()


@st.cache_data(ttl=120, show_spinner=False)
def load_stats():
    return service.stats()


@st.cache_data(ttl=120, show_spinner=False)
def load_case(change_id):
    return service.case_detail(change_id)


@st.cache_resource(show_spinner='Connecting the agents…')
def load_graph():
    from agents.graph import get_graph
    return get_graph()


def refresh():
    for f in (load_changes, load_stats, load_case):
        f.clear()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown('### 🛰️ GoaWatch')
    st.caption('Potential coastal and land-use changes in the Calangute–Candolim–Arpora belt, '
               'from free Sentinel-2 images (2023 → 2026).')
    show = st.radio('Show spots', ['In protected zones', 'Waiting for review', 'All 105 spots'], index=0)
    st.markdown('**Legend**')
    for key in ('awaiting_approval', 'refused', 'approved', 'rejected', 'dropped'):
        label, colour = STATUS[key]
        st.markdown(f"<span style='color:{colour};font-size:18px'>●</span> {label}", unsafe_allow_html=True)
    st.divider()
    pw_set = bool(os.getenv('REVIEWER_PASSWORD'))
    pw = st.text_input('Reviewer password', type='password', disabled=not pw_set,
                       help='Needed to run the agents or record a decision.' if pw_set
                       else 'Review actions are switched off on this deployment.')
    reviewer = pw_set and pw == os.getenv('REVIEWER_PASSWORD')
    if pw and not reviewer:
        st.error('Wrong password')
    elif reviewer:
        st.success('Reviewer mode on')
    st.divider()
    st.caption('Zone lines are **approximate** (OpenStreetMap + satellite water lines), not the official '
               'CZMP. Pixels are 10 m. Existing approvals cannot be seen from space. '
               'GoaWatch never decides legality — a person reviews every case.')

# ------------------------------------------------------------------ header
st.markdown('## GoaWatch — potential changes for review')
st.info('**Golden rule:** GoaWatch never says "illegal". It flags a *potential change for review*, '
        'cites the rules that may be relevant, and a human decides. Nothing is sent automatically.', icon='⚖️')

stats = load_stats()
c = st.columns(5)
c[0].metric('Spots detected', stats['spots'], help=f"{stats['area_m2'] / 1e4:.1f} ha in total")
c[1].metric('Touch a protected zone', stats['zone_hits'])
c[2].metric('Drafts waiting for review', stats['drafts_waiting'])
c[3].metric('Honest refusals', stats['refused'])
c[4].metric('Approved / rejected', f"{stats['approved']} / {stats['rejected']}")

# ------------------------------------------------------------------ map + detail
feats = load_changes()['features']
for f in feats:
    f['properties']['key'] = status_key(f['properties'])
if show == 'In protected zones':
    feats = [f for f in feats if f['properties']['zones']]
elif show == 'Waiting for review':
    feats = [f for f in feats if f['properties']['key'] == 'awaiting_approval']
ids = [f['properties']['id'] for f in feats]

left, right = st.columns([3, 2], gap='medium')
with left:
    m = folium.Map(location=CENTER, zoom_start=13, tiles=None, control_scale=True)
    folium.TileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                     attr='Esri, Maxar, Earthstar Geographics', name='Satellite').add_to(m)
    folium.TileLayer('OpenStreetMap', name='Streets').add_to(m)
    for z in load_zones()['features']:
        zt = z['properties']['zone_type']
        folium.GeoJson(z, name=ZONE_NAME.get(zt, zt), show=zt in ('NDZ_200m', 'CRZ_500m', 'water_buffer_50m'),
                       style_function=lambda _, col=ZONE_STYLE.get(zt, '#999'): {
                           'color': col, 'weight': 1.5, 'fillColor': col, 'fillOpacity': 0.12},
                       tooltip=ZONE_NAME.get(zt, zt)).add_to(m)
    spots = folium.FeatureGroup(name='Detected spots').add_to(m)
    for f in feats:
        p = f['properties']
        label, colour = STATUS[p['key']]
        folium.CircleMarker((p['lat'], p['lon']), radius=5 + min(8, math.sqrt(p['area_m2']) / 8),
                            color='white', weight=1.5, fill=True, fill_color=colour, fill_opacity=0.95,
                            tooltip=f"#{p['id']} · {label} · {int(p['area_m2'])} m²").add_to(spots)
    folium.LayerControl(collapsed=True).add_to(m)
    out = st_folium(m, height=560, width=None,
                    returned_objects=['last_object_clicked', 'last_object_clicked_tooltip'])

    click = (out or {}).get('last_object_clicked')
    if click and click != st.session_state.get('last_click'):
        st.session_state['last_click'] = click
        tip = (out or {}).get('last_object_clicked_tooltip') or ''
        picked = int(tip[1:].split(' ')[0]) if tip.startswith('#') else None
        if picked is None and feats:                        # nearest spot to the click
            picked = min(feats, key=lambda f: (f['properties']['lat'] - click['lat']) ** 2
                         + (f['properties']['lon'] - click['lng']) ** 2)['properties']['id']
        if picked in ids:
            st.session_state['spot'] = picked

with right:
    if not ids:
        st.write('No spots in this view.')
        st.stop()
    if st.session_state.get('spot') not in ids:
        st.session_state['spot'] = ids[0]
    cid = st.selectbox('Spot', ids, key='spot', format_func=lambda i: f'#{i}',
                       help='Or click a dot on the map')
    d = load_case(cid)
    ch, case, drafts = d['change'], d['case'] or {}, d['drafts']
    key = status_key({'case_status': case.get('status'), 'outcome': case.get('outcome')})
    label, colour = STATUS[key]
    st.markdown(f"#### Spot #{cid} &nbsp;<span style='background:{colour};color:white;padding:2px 8px;"
                f"border-radius:10px;font-size:13px'>{label}</span>", unsafe_allow_html=True)
    ev = case.get('evidence') or {}
    st.caption(f"{ev.get('place', '')} · {ch['lat']:.5f}, {ch['lon']:.5f} · "
               f"{ch['date_before'][:4]} → {ch['date_after'][:4]} · ~{int(ch['area_m2'])} m² · "
               f"model confidence {ch['confidence']:.2f} · [map](https://maps.google.com/?q={ch['lat']:.5f},{ch['lon']:.5f})")

    img = d['images'] or {}
    a, b = st.columns(2)
    if img.get('before'):
        a.image(img['before'], caption=f"Before ({ch['date_before'][:4]})", width='stretch')
        b.image(img['after'], caption=f"After ({ch['date_after'][:4]}) — red = detected change",
                width='stretch')
    st.caption('Sentinel-2, 10 m pixels. A change can be a new roof or structure, cleared land, or a demolition '
               '— the model cannot tell which.')

    zones = d['zones']
    st.markdown('**Zones (approximate):** ' + (', '.join(ZONE_LABEL.get(z, z) for z in zones) or 'none'))
    if case.get('reason'):
        st.markdown(f"**Agent:** {case['reason']}")
    rules = case.get('rules') or []
    if rules:
        with st.expander(f'Rules that may be relevant ({len(rules)})', expanded=True):
            for r in rules:
                st.markdown(f"- **{r['cite']}** — {r.get('reason', '')}")

    by_kind = {x['kind']: x for x in drafts if x['lang'] == 'en'}
    if 'refusal' in by_kind:
        st.warning(by_kind['refusal']['body'])
    waiting = case.get('status') == 'awaiting_approval' and case.get('outcome') == 'drafted'
    if 'whatsapp' in by_kind:
        st.markdown('**WhatsApp draft**')
        wa = st.text_area('WhatsApp draft', by_kind['whatsapp']['body'], height=110,
                          disabled=not (reviewer and waiting), label_visibility='collapsed')
        with st.expander('Letter to the Member Secretary, GCZMA', expanded=False):
            letter = st.text_area('Letter', by_kind['letter']['body'], height=420,
                                  disabled=not (reviewer and waiting), label_visibility='collapsed')
        if not waiting and by_kind['whatsapp'].get('decision'):
            st.success(f"Decision: **{by_kind['whatsapp']['decision']}** "
                       f"({(by_kind['whatsapp'].get('decided_at') or '')[:16].replace('T', ' ')})")

        if reviewer and waiting:
            g = load_graph()
            b1, b2, b3 = st.columns(3)
            try:
                if b1.button('✅ Approve', width='stretch'):
                    service.decide(g, cid, 'approved')
                    refresh(); st.rerun()
                if b2.button('✏️ Save edits', width='stretch'):
                    edits = {k: v for k, v, old in (('whatsapp', wa, by_kind['whatsapp']['body']),
                                                    ('letter', letter, by_kind['letter']['body'])) if v != old}
                    service.decide(g, cid, 'edited', edits)
                    refresh(); st.rerun()
                if b3.button('❌ Reject', width='stretch'):
                    service.decide(g, cid, 'rejected')
                    refresh(); st.rerun()
            except ValueError as e:
                st.error(str(e))
            st.caption('Nothing is sent — a decision only marks the drafts. A person sends them.')

    if reviewer and zones and st.button('🔁 Run the agents again on this spot'):
        with st.spinner('Triage → evidence → legal search → drafting… (5–20 s)'):
            try:
                service.run_case(load_graph(), cid)
            except Exception as e:  # noqa: BLE001
                st.error(f'Run failed: {e}')
        refresh(); st.rerun()

st.divider()
with st.expander('How it works and how well'):
    st.markdown("""
1. **Detect:** a Siamese U-Net compares 2023 and 2026 dry-season Sentinel-2 images (test F1 0.28, about 6× an NDBI baseline).
2. **Zones:** PostGIS checks each spot against approximate CRZ / No Development Zone / creek / paddy layers.
3. **Rules:** clause-level search over the CRZ Notification 2019 (recall@5 0.80 on held-out questions).
4. **Agents (LangGraph):** triage → evidence → legal → draft, with guardrails, then a **pause for a human**.
5. **Evaluated:** 30 labelled cases, an LLM judge plus deterministic checks; the failures are written up openly.

Code, results and failure analysis: [github.com/jayeshtupkar15/GoaWatch](https://github.com/jayeshtupkar15/GoaWatch)
""")
