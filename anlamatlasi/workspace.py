"""Shared data identity and navigation contract."""
import hashlib
import json
WORKSPACES=("Anlam Atlası","Veri Stüdyosu","Benzerlik Laboratuvarı","İzdüşüm Laboratuvarı","Türkçe Dil Laboratuvarı","Sistem ve Performans")
OPERATIONAL_WORKSPACES=("Yükselen Konular","Bilgi Bankası Eksik Analizi","Arama Davranışı Testi","Belge Paragraf Arama")
ALL_WORKSPACES=WORKSPACES+OPERATIONAL_WORKSPACES
DERIVED=("projection_result","projection_3d_result","semantic_result","cluster_result","density_result","outlier_result","quality:result","new_projection_point","atlas_selected_ids","atlas_selection_scope","restored_selection","restored_active_selection","sim:result","ling:result","mismatch_decisions")
def revision(records):
    return hashlib.sha256(json.dumps(records,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()
def set_records(state,records):
    key=revision(records)
    if state.get("dataset_revision")!=key:
        for k in list(state):
            if k in DERIVED or k.startswith(("document_index:","atlas_selection:","atlas_generation:","chartgen:","emerging:")):
                state.pop(k,None)
    state["dataset_revision"]=key
    state["dataset_records"]=records
