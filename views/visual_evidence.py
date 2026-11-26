from pathlib import Path
import json
from modules.investigation_manager import get_evidence, verify_evidence, save_visual, load_visual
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
    case_id=st.session_state.get('active_evidence_id')
    if not case_id:
        st.info('Register evidence or select an investigation in the sidebar.'); return
    try:
        evidence=get_evidence(case_id); verify_evidence(evidence)
        saved=load_visual(evidence)
    except Exception as exc:
        st.error(str(exc)); return
    digest=evidence['sha256']
    st.caption(f"Active investigation: {case_id} | {evidence['original_filename']}")
    with st.container(border=True):
        a,b=st.columns([3,2])
        with a:
            st.video(evidence['stored_path']); st.caption('Registered evidence — no re-upload required.')
        with b:
            st.subheader('Analysis settings')
            settings=saved.get('analysis_settings',{}) if saved else {}
            n=st.slider('Sampled frames',3,20,settings.get('sample_count',10),key='samples_'+case_id)
            research=st.toggle('Include ViT and FFT research models',settings.get('research',True),key='research_'+case_id)
            run=st.button('Run investigation',icon=':material/play_circle:',type='primary',use_container_width=True)
    if run:
        bar=st.progress(0,text='Analyzing facial evidence')
        try:
            verify_evidence(evidence)
            r=analyze_video(evidence['stored_path'],sample_count=n,include_research_models=research,progress_callback=lambda v:bar.progress(float(v)))
            save_visual(evidence,r,n,research)
            saved=load_visual(evidence)
            st.success('Results saved to this investigation.')
        except Exception as exc:
            st.exception(exc); return
        finally: bar.empty()
    if saved is None: return
    r=saved; summaries=r['model_summary']
    if r['analysis_settings'] != {'sample_count':n,'research':research}:
        st.warning('Showing the last saved analysis. Run investigation to apply the changed settings.')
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
            idx=st.select_slider('Inspect frame',options=list(range(len(previews))),format_func=lambda i:f"{previews[i]['timestamp_seconds']:.2f}s",key='inspect_face_'+case_id); x=previews[idx]; a,b=st.columns([3,1]); a.image(x['image'],caption=f"Frame {x['frame_index']}"); b.image(x['face'],caption='Face crop'); b.write('EfficientNet: '+x['prediction'])
        else: st.info('No face previews.')
    with tabs[3]:
        if previews:
            idx=st.select_slider('Inspect spectrum',options=list(range(len(previews))),format_func=lambda i:f"{previews[i]['timestamp_seconds']:.2f}s",key='inspect_fft_'+case_id); x=previews[idx]; spec=compute_fft_spectrum(Image.fromarray(x['face'])); a,b=st.columns([1,2]); a.image(x['face']); fig=go.Figure(go.Heatmap(z=spec['log_magnitude'],colorscale='Magma')); fig.update_layout(height=390,yaxis=dict(autorange='reversed',scaleanchor='x')); b.plotly_chart(fig,use_container_width=True); st.caption('Log FFT magnitude; descriptive spectrum, not attribution.')
        else: st.info('No frequency evidence.')
    with tabs[4]:
        st.subheader('Investigation export'); st.code(digest,language=None); st.caption('PDF contains metadata, model scores, temporal plots, frame records, facial previews, FFT spectra and limitations.')
        from modules.investigation_manager import result_path
        pdf_path=result_path(case_id).parent/'visual_report.pdf'
        # Report bytes are rebuilt from the current saved result to prevent stale exports.
        if st.button('Generate detailed PDF',icon=':material/picture_as_pdf:',type='primary'):
            with st.spinner('Building report...'):
                pdf=build_report(r)
                pdf_path.write_bytes(pdf)
                st.download_button('Download PDF',pdf,file_name=case_id+'_visual.pdf',mime='application/pdf',icon=':material/download:')
        st.download_button('Download structured JSON',json.dumps({k:v for k,v in r.items() if k!='previews'},indent=2),file_name=case_id+'_visual.json',mime='application/json')
