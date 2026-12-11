"""Metadata predicates and bidirectional linked chart/atlas selection."""
import hashlib
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from .filtering import Predicate, categories, numeric, value_of, filter_records, distribution, chart_selection

def controls(records, scope):
    st.subheader("Bağlantılı Grafikler ve Filtreler")
    fields=[None,*sorted({k for r in records for k in r["metadata"]})]
    predicates=[]
    for j in range(2):
        enabled=st.checkbox(f"Metadata filtresi {j+1}",key=f"filter:{scope}:{j}")
        if not enabled:
            continue
        field=st.selectbox("Alan",fields,format_func=lambda x:"Metin uzunluğu" if x is None else x,key=f"field:{scope}:{j}")
        kind=st.radio("Filtre türü",["Kategori","Sayısal aralık"],horizontal=True,key=f"kind:{scope}:{j}")
        if kind=="Kategori":
            options=categories(records,field)
            chosen=st.multiselect("Değerler",options,default=options,key=f"values:{scope}:{j}:{field}")
            predicates.append(Predicate(field,categories=tuple(chosen)))
        else:
            values=[numeric(value_of(r,field)) for r in records]
            values=[v for v in values if v is not None]
            if not values:
                st.warning("Sayısal değer yok.")
                predicates.append(Predicate(field,categories=()))
            elif min(values)==max(values):
                predicates.append(Predicate(field,bounds=(min(values),max(values))))
            else:
                bounds=st.slider("Aralık",min(values),max(values),(min(values),max(values)),key=f"range:{scope}:{j}:{field}")
                predicates.append(Predicate(field,bounds=tuple(bounds)))
    return filter_records(records,predicates)

def chart_panel(records, scope, atlas_ids, defer_summary=False):
    st.caption("Grafik seçimi atlası filtreler; atlas seçimi özet grafiğini ve tabloyu günceller.")
    fields=[None,*sorted({k for r in records for k in r["metadata"]})]
    field=st.selectbox("Grafik alanı",fields,format_func=lambda x:"Metin uzunluğu" if x is None else x,key="chartfield:"+scope)
    kind=st.selectbox("Grafik türü",["bar","histogram"],format_func=lambda x:"Kategori dağılımı" if x=="bar" else "Histogram",key="chartkind:"+scope)
    bins=st.slider("Aralık sayısı",2,50,10,key="bins:"+scope) if kind=="histogram" else 10
    groups=distribution(records,field,kind,bins)
    rev=hashlib.sha256(json.dumps([scope,field,kind,bins,[r["row_id"] for r in records]],ensure_ascii=False).encode()).hexdigest()
    generation="chartgen:"+scope
    if st.button("Grafik seçimini temizle",key="chartclear:"+scope):
        st.session_state[generation]=st.session_state.get(generation,0)+1
    fig=go.Figure(go.Bar(x=[g[0] for g in groups],y=[g[1] for g in groups],customdata=[[i] for i in range(len(groups))]))
    fig.update_layout(clickmode="event+select",dragmode="select",xaxis_title=str(field or "Metin uzunluğu"),yaxis_title="Kayıt sayısı")
    event=st.plotly_chart(fig,key="linked:"+rev+":"+str(st.session_state.get(generation,0)),on_select="rerun",selection_mode=("points","box","lasso"),use_container_width=True)
    chosen=chart_selection(event,groups)
    filtered=filter_records(records,selections=(chosen if chosen else None,))
    config=(field,kind,bins,rev)
    if defer_summary:
        return filtered,config
    render_summary(filtered,atlas_ids,config)
    return filtered

def render_summary(filtered,atlas_ids,config):
    field,kind,bins,rev=config
    current=filter_records(filtered,selections=(atlas_ids if atlas_ids else None,))
    summary=distribution(current,field,kind,bins)
    fig=go.Figure(go.Bar(x=[g[0] for g in summary],y=[g[1] for g in summary])).update_layout(title="Seçili kayıt dağılımı")
    st.plotly_chart(fig,key="summary:"+rev,use_container_width=True)
    from .persistence import chart_html
    st.download_button("Dağılım grafiğini HTML indir",chart_html(fig),"distribution.html","text/html",key="export:summary:"+rev)
    st.metric("Bağlantılı kayıt",len(current))
    st.dataframe(pd.DataFrame([{"Kimlik":r["row_id"],"Metin":r["text"],**{"Metadata: "+k:str(v) for k,v in r["metadata"].items()}} for r in current]),hide_index=True)
    return filtered
