import json
import pandas as pd
import plotly.express as px
import streamlit as st
from .dashboard import KINDS,validate_layout,combine,load_layout
from .persistence import chart_html
def render_dashboard(records,scope):
    st.subheader("Dashboard Stüdyosu")
    key="dashboard:layout"
    if key not in st.session_state:st.session_state[key]=[{"id":0,"kind":"bar","width":1},{"id":1,"kind":"histogram","width":1}]
    editing=st.checkbox("Düzenleme modu",value=True,key="dashboard:edit")
    layout=st.session_state[key]
    if editing:
        kind=st.selectbox("Yeni grafik türü",KINDS,key="dashboard:addkind")
        if st.button("Grafik ekle",disabled=len(layout)>=12):
            layout.append({"id":max([p["id"] for p in layout],default=-1)+1,"kind":kind,"width":1})
        if st.button("Varsayılan düzene dön"):
            st.session_state[key]=[{"id":0,"kind":"bar","width":1},{"id":1,"kind":"histogram","width":1}]
            st.rerun()
        upload=st.file_uploader("Dashboard düzeni aç",type=["json"],key="dashboard:upload")
        if st.button("Düzeni yükle",disabled=upload is None):
            try:st.session_state[key]=load_layout(upload.getvalue());st.rerun()
            except (ValueError,TypeError,UnicodeError) as exc:st.error(str(exc))
        st.download_button("Dashboard düzenini kaydet",json.dumps(layout).encode(),"dashboard.json","application/json")
    mode=st.radio("Filtre birleştirme",["AND","OR"],horizontal=True,key="dashboard:mode")
    fields=sorted({k for r in records for k in r["metadata"]})
    frame=pd.DataFrame([{"ID":r["row_id"],"Metin":r["text"],"Uzunluk":len(r["text"]),**{"meta:"+k:r["metadata"].get(k) for k in fields}} for r in records])
    if frame.empty:return records
    for col in frame.columns:
        if col.startswith("meta:"):frame[col]=frame[col].map(lambda x:json.dumps(x,ensure_ascii=False) if isinstance(x,(list,dict)) else x)
    selections=[]
    for i,p in enumerate(list(layout)):
        pid=p["id"];prefix=f"dash:{scope}:{pid}"
        with st.container(border=True):
            if editing:
                cols=st.columns(4)
                if cols[0].button("Yukarı",key=prefix+":up",disabled=i==0):
                    layout[i-1],layout[i]=layout[i],layout[i-1];st.rerun()
                if cols[1].button("Aşağı",key=prefix+":down",disabled=i==len(layout)-1):
                    layout[i+1],layout[i]=layout[i],layout[i+1];st.rerun()
                if cols[2].button("Çoğalt",key=prefix+":copy",disabled=len(layout)>=12):
                    layout.append({**p,"id":max(x["id"] for x in layout)+1});st.rerun()
                if cols[3].button("Kaldır",key=prefix+":remove"):
                    layout.pop(i);st.rerun()
            kind=st.selectbox("Grafik türü",KINDS,index=KINDS.index(p["kind"]),key=prefix+":kind")
            p["kind"]=kind
            x=st.selectbox("X alanı",["Uzunluk",*["meta:"+k for k in fields]],key=prefix+":x")
            y=st.selectbox("Y alanı",["Uzunluk",*["meta:"+k for k in fields]],key=prefix+":y")
            title=st.text_input("Grafik başlığı",kind,key=prefix+":title")
            try:
                if kind=="bar":fig=px.bar(frame,x=x,y=y,custom_data=["ID"],title=title)
                elif kind=="histogram":fig=px.histogram(frame,x=x,title=title)
                elif kind=="scatter":fig=px.scatter(frame,x=x,y=y,custom_data=["ID"],title=title)
                elif kind=="line":fig=px.line(frame,x=x,y=y,custom_data=["ID"],title=title)
                elif kind=="box":fig=px.box(frame,x=x,y=y,title=title)
                elif kind=="pie":fig=px.pie(frame,names=x,title=title)
                else:fig=px.density_heatmap(frame,x=x,y=y,title=title)
                if kind in ("bar","scatter","line"):
                    event=st.plotly_chart(fig,key=prefix+":chart",on_select="rerun",selection_mode=("points","box","lasso"))
                    ids=[q["customdata"][0] for q in event.get("selection",{}).get("points",[]) if q.get("customdata")]
                    selections.append(ids or None)
                else:
                    st.plotly_chart(fig,key=prefix+":chart")
                    st.caption("Bu grafik türünde seçim bağlantısı henüz yok.")
                st.download_button("HTML indir",chart_html(fig),f"chart-{pid}.html","text/html",key=prefix+":export")
            except (ValueError,TypeError) as exc:st.warning(f"Grafik oluşturulamadı: {exc}")
    ids=set(combine(frame["ID"],selections,mode))
    result=[r for r in records if r["row_id"] in ids]
    st.metric("Dashboard seçimi",len(result))
    st.dataframe(frame[frame["ID"].isin(ids)],hide_index=True)
    return result
