from pathlib import Path
import streamlit as st
from views.investigation import show_investigation
from views.visual_evidence import render_visual_evidence

st.set_page_config(page_title='PoseTrust | Forensic Intelligence',page_icon='◈',layout='wide',initial_sidebar_state='expanded')
st.markdown('<style>'+ (Path(__file__).parent/'assets'/'style.css').read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)

def overview():
    st.caption('POSETRUST / RESEARCH WORKSPACE')
    st.markdown('<div class="hero"><div class="eyebrow">FORENSIC INTELLIGENCE / 2026</div><h1>Evidence beyond appearance.</h1><p>Investigate facial artifacts, motion and audio-visual consistency in a single research workspace.</p></div>',unsafe_allow_html=True)
    st.page_link(visual,label='Launch visual investigation',icon=':material/arrow_forward:')
    st.subheader('Visual research benchmark')
    for c,(name,value) in zip(st.columns(4),[('EfficientNet accuracy','97.71%'),('ViT + FFT accuracy','84.64%'),('Fusion macro F1','81.95%'),('Held-out images','5,514')]):
        with c: st.metric(name,value,border=True)
    st.caption('Image-level research results, not video-level accuracy.')
    st.subheader('Investigation workspace')
    for cols,items in [(st.columns(3),[(investigation,'Evidence intake','Register video and SHA-256 fingerprints',True),(visual,'Visual intelligence','Inspect facial crops and four models',True),(pose,'Pose dynamics','Whole-body motion analysis',False)]),(st.columns(3),[(audio,'Audio evidence','Speech and synchronization',False),(fusion,'Multimodal fusion','Cross-modal research',False),(reports,'Forensic reports','Export visual investigation PDF',True)])]:
        for col,(page,title,desc,ready) in zip(cols,items):
            with col,st.container(border=True):
                st.caption('AVAILABLE' if ready else 'PLANNED'); st.subheader(title); st.write(desc); st.page_link(page,label='Open workspace',icon=':material/arrow_forward:')

def pending(title,description):
    st.title(title); st.info(description+' — under development. No model results are available yet.')
def pose_page(): pending('Pose dynamics','Whole-body keypoint and temporal analysis')
def audio_page(): pending('Audio evidence','Audio and synchronization analysis')
def fusion_page(): pending('Multimodal fusion','Trained cross-modal attention')
def explain_page(): pending('Explainability','Model attribution')
def report_page():
    st.title('Forensic reports'); st.write('Generate a report from a completed visual investigation.'); st.page_link(visual,label='Open visual investigation',icon=':material/arrow_forward:')
    r=st.session_state.get('visual_analysis_result'); pdf=st.session_state.get('visual_pdf')
    if r:
        from modules.pdf_report import build_report
        if st.button('Generate PDF for '+r['video_name'],icon=':material/picture_as_pdf:'): pdf=build_report(r); st.session_state['visual_pdf']=pdf
        if pdf: st.download_button('Download latest visual report',pdf,file_name='PoseTrust_report.pdf',mime='application/pdf')
def evaluation_page():
    import pandas as pd
    st.title('Model evaluation'); st.caption('Held-out facial images only; no video-level accuracy claim.')
    st.dataframe(pd.DataFrame({'Model':['EfficientNet','Frozen ViT','FFT-only','ViT + FFT'],'Accuracy (%)':[97.71,83.51,76.30,84.64],'Macro F1 (%)':[97.06,80.82,72.17,81.95]}),hide_index=True,use_container_width=True)
    st.info('Fusion improvement over frozen ViT is descriptive; group-bootstrap confidence intervals crossed zero.')

home=st.Page(overview,title='Overview',icon=':material/dashboard:',default=True)
investigation=st.Page(show_investigation,title='New Investigation',icon=':material/folder_open:')
visual=st.Page(render_visual_evidence,title='Visual Evidence',icon=':material/face:')
pose=st.Page(pose_page,title='Pose Dynamics',icon=':material/accessibility_new:')
audio=st.Page(audio_page,title='Audio Evidence',icon=':material/graphic_eq:')
fusion=st.Page(fusion_page,title='Multimodal Fusion',icon=':material/hub:')
explain=st.Page(explain_page,title='Explainability',icon=':material/visibility:')
reports=st.Page(report_page,title='Forensic Reports',icon=':material/description:')
evaluation=st.Page(evaluation_page,title='Model Evaluation',icon=':material/analytics:')
with st.sidebar:
    st.markdown('<div class="brand-title">◈ POSETRUST</div><div class="brand-subtitle">FORENSIC INTELLIGENCE</div>',unsafe_allow_html=True)
pg=st.navigation({'WORKSPACE':[home,investigation],'EVIDENCE':[visual,pose,audio,fusion,explain],'RESEARCH':[reports,evaluation]})
with st.sidebar: st.divider(); st.caption('Research prototype · v0.2.1 · CPU')
pg.run()
st.caption('POSETRUST / RESEARCH EDITION 2026')
