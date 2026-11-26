"""Interactive attribution of saved facial evidence, without another upload."""
import io
import hashlib
import streamlit as st
from PIL import Image
from modules.investigation_manager import get_evidence, load_visual, result_path
from modules.gradcam import explain_face


def render_explainability():
    st.caption('WORKSPACE / EXPLAINABLE AI')
    st.title('Visual explainability')
    st.write('Inspect class-specific Grad-CAM attribution for EfficientNet-B0.')
    case = st.session_state.get('active_evidence_id')
    if not case:
        st.info('Select a registered investigation in the sidebar.'); return
    try:
        evidence = get_evidence(case)
        saved = load_visual(evidence)
    except Exception as exc:
        st.error(str(exc)); return
    st.caption(f"{case} | {evidence['original_filename']}")
    if not saved or not saved['previews']:
        st.info('Complete visual analysis with valid detected faces first.'); return
    previews = saved['previews']
    idx = st.select_slider('Inspect sampled timestamp', options=list(range(len(previews))),
                           format_func=lambda i: f"{previews[i]['timestamp_seconds']:.2f}s / frame {previews[i]['frame_index']}", key='cam_frame_'+case)
    p = previews[idx]
    target = st.radio('Explain evidence supporting', [0,1], format_func=lambda i: ['Fake class','Real class'][i], horizontal=True, key='cam_target_'+case)
    st.image(p['image'], caption='Sampled video frame', width=480)
    key = (case, evidence['sha256'], result_path(case).stat().st_mtime_ns, p['frame_index'], target, hashlib.sha256(p['face'].tobytes()).hexdigest())
    if st.button('Generate Grad-CAM', icon=':material/visibility:', type='primary'):
        try:
            with st.spinner('Computing class-specific gradients...'):
                result = explain_face(p['face'], target)
            st.session_state['cam_result'] = (key, result)
        except Exception as exc:
            st.exception(exc); return
    cached = st.session_state.get('cam_result')
    if not cached or cached[0] != key: return
    r = cached[1]
    a,b = st.columns(2)
    a.metric('Fake score', f"{r['fake_score']:.2%}")
    b.metric('Real score', f"{r['real_score']:.2%}")
    for c, field, title in zip(st.columns(3), ['face','heatmap','overlay'], ['Original face','Class activation map','Attribution overlay']):
        with c: st.image(r[field], caption=title, use_container_width=True)
    if not r['informative']:
        st.warning('No spatially varying positive attribution for this target. Do not interpret the heatmap as localized evidence.')
    st.info('Warm colors indicate relatively stronger positive influence on the selected class logit. Maps are normalized per image and are not manipulation masks or calibrated confidence.')
    buf = io.BytesIO(); Image.fromarray(r['overlay']).save(buf, format='PNG')
    st.download_button('Download attribution overlay', buf.getvalue(), file_name=f'{case}_frame{p["frame_index"]}_class{target}_gradcam.png', mime='image/png', icon=':material/download:')
