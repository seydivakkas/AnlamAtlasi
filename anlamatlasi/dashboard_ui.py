import json
import pandas as pd
import plotly.express as px
import streamlit as st
from .dashboard import KINDS,validate_layout,combine,load_layout
from .persistence import chart_html
def render_dashboard(records,scope,projection=None):
    st.subheader("Dashboard Stüdyosu")
    key="dashboard:layout"
    defaults = [
        {"id": index, "kind": kind, "width": 1}
        for index, kind in enumerate(("bar", "pie", "histogram", "scatter"))
    ]
    if key not in st.session_state:
        st.session_state[key] = defaults
    editing=st.checkbox("Düzenleme modu",value=False,key="dashboard:edit")
    layout=st.session_state[key]
    if editing:
        kind=st.selectbox("Yeni grafik türü",KINDS,key="dashboard:addkind")
        if st.button("Grafik ekle",disabled=len(layout)>=12):
            layout.append({"id":max([p["id"] for p in layout],default=-1)+1,"kind":kind,"width":1})
        if st.button("Varsayılan düzene dön"):
            st.session_state[key]=defaults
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
    frame["Kayıt"] = 1
    coordinate_fields = []
    if projection is not None:
        coordinates = dict(zip(projection.row_ids, projection.coordinates))
        coordinate_fields = [f"{projection.config.method}-{index + 1}" for index in range(2)]
        for index, name in enumerate(coordinate_fields):
            frame[name] = frame["ID"].map(lambda row_id: coordinates[row_id][index])
    for col in frame.columns:
        if col.startswith("meta:"):frame[col]=frame[col].map(lambda x:json.dumps(x,ensure_ascii=False) if isinstance(x,(list,dict)) else x)
    selections=[]
    panels = []
    for start in range(0, len(layout), 4):
        panels.extend(st.columns([item["width"] for item in layout[start:start + 4]], gap="small"))
    category = next((f"meta:{field}" for field in fields if field.casefold() in {"kategori", "category"}), "Uzunluk")
    year = next((f"meta:{field}" for field in fields if field.casefold() in {"yıl", "year"}), "Uzunluk")
    titles = {"bar": "Kayıt Dağılımı", "pie": "Kategori Dağılımı", "histogram": "Metin Uzunluğu Dağılımı",
              "scatter": "Kayıt Dağılımı", "line": "Çizgi Grafik", "box": "Kutu Grafiği", "heatmap": "Yoğunluk"}
    for i,p in enumerate(list(layout)):
        pid=p["id"];prefix=f"dash:{scope}:{pid}"
        with panels[i], st.container(border=True):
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
            kind = p["kind"]
            axes = ["Uzunluk", "Kayıt", *coordinate_fields, *["meta:" + field for field in fields]]
            if kind == "scatter" and coordinate_fields:
                x_default, y_default = coordinate_fields
            else:
                x_default = category if kind == "pie" else year if kind == "bar" else "Uzunluk"
                y_default = "Kayıt" if kind == "bar" else "Uzunluk"
            x = st.session_state.get(prefix + ":saved-x", x_default)
            y = st.session_state.get(prefix + ":saved-y", y_default)
            title = st.session_state.get(prefix + ":saved-title", titles.get(kind, "Grafik"))
            x = x if x in axes else x_default
            y = y if y in axes else y_default
            if editing:
                kind=st.selectbox("Grafik türü",KINDS,index=KINDS.index(kind),key=prefix+":kind")
                p["kind"]=kind
                x=st.selectbox("X alanı",axes,index=axes.index(x),key=prefix+":x")
                y=st.selectbox("Y alanı",axes,index=axes.index(y),key=prefix+":y")
                title=st.text_input("Grafik başlığı",title,key=prefix+":title")
                st.session_state[prefix + ":saved-x"] = x
                st.session_state[prefix + ":saved-y"] = y
                st.session_state[prefix + ":saved-title"] = title
            try:
                if kind=="bar":fig=px.bar(frame,x=x,y=y,custom_data=["ID"],title=title)
                elif kind=="histogram":fig=px.histogram(frame,x=x,title=title)
                elif kind=="scatter":fig=px.scatter(frame,x=x,y=y,custom_data=["ID"],title=title)
                elif kind=="line":fig=px.line(frame,x=x,y=y,custom_data=["ID"],title=title)
                elif kind=="box":fig=px.box(frame,x=x,y=y,title=title)
                elif kind=="pie":fig=px.pie(frame,names=x,title=title)
                else:fig=px.density_heatmap(frame,x=x,y=y,title=title)
                fig.update_layout(template="plotly_white", height=210, margin=dict(l=12,r=12,t=36,b=20))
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
