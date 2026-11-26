from pathlib import Path
import hashlib, tempfile, json
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from PIL import Image
from modules.video_analysis import analyze_video
from modules.fft_features import compute_fft_spectrum
from modules.pdf_report import build_report

PALETTE=['#494E6B','#985E6D','#98878F','#527E83']
def render_visual_evidence():
    st.caption('WORKSPACE / VISUAL INTELLIGENCE')
    st.title('Visual investigation')
    st.caption('Inspect facial evidence, compare models and export a forensic record.')
    with st.container(border=True):
        a,b=st.columns([3,2])
        with a:
            uploaded=st.file_uploader('Video evidence',type=['mp4','mov','avi','mkv'],key='visual_video_upload')
            if uploaded: st.video(uploaded.getvalue())
        with b:
            st.subheader('Analysis settings')
            n=st.slider('Sampled frames',3,20,10)
            research=st.toggle('Include ViT and FFT research models',True)
            run=st.button('Run investigation',icon=':material/play_circle:',type='primary',use_container_width=True,disabled=uploaded is None)
    if uploaded is None: return
    data=uploaded.getvalue(); digest=hashlib.sha256(data).hexdigest(); key=(digest,uploaded.name,n,research)
    if run:
        st.session_state.pop('visual_analysis_result',None); st.session_state.pop('visual_analysis_key',None); st.session_state.pop('visual_pdf',None)
        bar=st.progress(0,text='Analyzing facial evidence')
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/('evidence'+Path(uploaded.name).suffix); path.write_bytes(data)
                r=analyze_video(path,sample_count=n,include_research_models=research,progress_callback=lambda v:bar.progress(float(v)))
            r.update(video_name=uploaded.name,sha256=digest)
            st.session_state['visual_analysis_result']=r; st.session_state['visual_analysis_key']=key
        except Exception as exc: st.exception(exc)
        finally: bar.empty()
    if st.session_state.get('visual_analysis_key')!=key: return
    r=st.session_state['visual_analysis_result']; summaries=r['model_summary']
    for c,(label,value) in zip(st.columns(4),[('Sampled frames',r['sampled_frames']),('Valid faces',r['valid_face_frames']),('Face coverage',f"{r['face_coverage']:.0%}"),('Processing time',f"{r['processing_time_seconds']:.2f}s")]):
        with c: st.metric(label,value,border=True)
    st.info(r['assessment']+' — preliminary screening, not an authenticity verdict.')
    scores=[s['mean_fake_score'] for s in summaries.values()]
    if scores and min(scores)<.5<=max(scores): st.warning('Model disagreement: visual evidence is inconclusive.')
    if r['low_quality_frames'] or r['skipped_frames'] or r['multiple_face_frames']: st.warning(f"Quality flags: {r['low_quality_frames']} low sharpness; {r['skipped_frames']} skipped; {r['multiple_face_frames']} multiple-face frames (largest face selected).")
    tabs=st.tabs([':material/analytics: Model comparison',':material/timeline: Timeline',':material/face: Facial evidence',':material/waves: Frequency',':material/description: Report'])
    with tabs[0]:
        if summaries:
            for c,s in zip(st.columns(len(summaries)),summaries.values()):
                with c:
                    st.metric(s['model'],f"{s['mean_fake_score']:.2%}",border=True); st.caption(f"{s['fake_predicted_frames']}/{s['analyzed_frames']} frames predicted fake")
            fig=go.Figure(go.Bar(x=scores,y=[s['model'] for s in summaries.values()],orientation='h',marker_color=PALETTE[:len(scores)],hovertemplate='%{y}: %{x:.2%}<extra></extra>')); fig.add_vline(x=.5,line_dash='dash'); fig.update_xaxes(range=[0,1],tickformat='.0%'); fig.update_layout(height=330,margin=dict(l=15,r=20,t=15,b=15)); st.plotly_chart(fig,use_container_width=True)
        else: st.info('No valid facial evidence.')
        st.caption('Scores are not calibrated forensic probabilities. Local ViT/FFT parity is unverified.')
    with tabs[1]:
        rows=[]
        for x in r['frame_results']:
            rows.append({'Frame':x['frame_index'],'Seconds':x['timestamp_seconds'],'Status':x['status'],'Sharpness':x.get('blur_score'),**{k:p['fake_score'] for k,p in x.get('predictions',{}).items()}})
        df=pd.DataFrame(rows); fig=go.Figure()
        for i,k in enumerate(summaries): fig.add_trace(go.Scatter(x=df['Seconds'],y=df[k],mode='lines+markers',name=k,line=dict(color=PALETTE[i]),connectgaps=False))
        fig.update_layout(xaxis_title='Video timestamp (s)',yaxis_title='Fake score',yaxis_range=[0,1],height=370); st.plotly_chart(fig,use_container_width=True); st.dataframe(df,use_container_width=True,hide_index=True)
    previews=r['previews']
    with tabs[2]:
        if previews:
            idx=st.select_slider('Inspect frame',options=list(range(len(previews))),format_func=lambda i:f"{previews[i]['timestamp_seconds']:.2f}s",key='inspect_face'); x=previews[idx]; a,b=st.columns([3,1]); a.image(x['image'],caption=f"Frame {x['frame_index']}"); b.image(x['face'],caption='Face crop'); b.write('EfficientNet: '+x['prediction'])
        else: st.info('No face previews.')
    with tabs[3]:
        if previews:
            idx=st.select_slider('Inspect spectrum',options=list(range(len(previews))),format_func=lambda i:f"{previews[i]['timestamp_seconds']:.2f}s",key='inspect_fft'); x=previews[idx]; spec=compute_fft_spectrum(Image.fromarray(x['face'])); a,b=st.columns([1,2]); a.image(x['face']); fig=go.Figure(go.Heatmap(z=spec['log_magnitude'],colorscale='Magma')); fig.update_layout(height=390,yaxis=dict(autorange='reversed',scaleanchor='x')); b.plotly_chart(fig,use_container_width=True); st.caption('Log FFT magnitude; descriptive spectrum, not attribution.')
        else: st.info('No frequency evidence.')
    with tabs[4]:
        st.subheader('Investigation export'); st.code(digest,language=None); st.caption('PDF contains metadata, model scores, temporal plots, frame records, facial previews, FFT spectra and limitations.')
        if st.button('Generate detailed PDF',icon=':material/picture_as_pdf:',type='primary'):
            with st.spinner('Building report...'): st.session_state['visual_pdf']=build_report(r)
        if 'visual_pdf' in st.session_state: st.download_button('Download PDF',st.session_state['visual_pdf'],file_name='PoseTrust_'+digest[:12]+'.pdf',mime='application/pdf',icon=':material/download:')
        st.download_button('Download structured JSON',json.dumps({k:v for k,v in r.items() if k!='previews'},indent=2),file_name='PoseTrust_'+digest[:12]+'.json',mime='application/json')
