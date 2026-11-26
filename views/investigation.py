import json
import streamlit as st
from modules.evidence import register_evidence, calculate_sha256
from modules.preprocessing import extract_video_metadata, extract_sample_frames
from modules.investigation_manager import find_duplicate, get_evidence, verify_evidence


def show_investigation():
    st.title('Evidence intake')
    st.caption('Register once, investigate across all evidence modules.')
    upload = st.file_uploader('Upload evidence video', type=['mp4','mov','avi','mkv'], key='evidence_uploader')
    if upload is not None and st.button('Register & process evidence', type='primary', icon=':material/folder_open:'):
        try:
            with st.spinner('Registering evidence...'):
                duplicate = find_duplicate(calculate_sha256(upload.getvalue()))
                record = duplicate or register_evidence(upload)
                verify_evidence(record)
                st.session_state['active_evidence_id'] = record['evidence_id']
                st.session_state['intake_notice'] = 'Duplicate file detected; existing investigation reopened.' if duplicate else 'New evidence registered.'
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
    if notice := st.session_state.pop('intake_notice',None): st.success(notice)
    case_id = st.session_state.get('active_evidence_id')
    if not case_id:
        st.info('Register a video to begin, or select an existing case in the sidebar.'); return
    try:
        record = get_evidence(case_id); verify_evidence(record)
        cached = st.session_state.get('investigation',{})
        if cached.get('evidence',{}).get('evidence_id') != case_id:
            metadata = extract_video_metadata(record['stored_path'])
            frames = extract_sample_frames(record['stored_path'],case_id,number_of_frames=10)
            cached = {'evidence':record,'metadata':metadata,'frames':frames}
            st.session_state['investigation'] = cached
        metadata, frames = cached['metadata'],cached['frames']
    except Exception as exc:
        st.error(str(exc)); return
    st.divider(); st.subheader(record['original_filename']); st.caption(case_id)
    a,b = st.columns([3,2]); a.video(record['stored_path'])
    for label,key in [('Duration (s)','duration_seconds'),('Resolution','resolution'),('Frame rate','fps'),('Total frames','total_frames')]: b.metric(label,metadata.get(key,'Unavailable'))
    st.success('SHA-256 integrity verified'); st.code(record['sha256'],language=None)
    st.caption('Integrity verifies file identity, not authenticity. Registration UTC: '+record['registered_at_utc'])
    st.download_button('Download evidence record',json.dumps({'evidence':record,'metadata':metadata},indent=2),file_name=case_id+'.json',mime='application/json')
    st.subheader('Sample frames')
    for start in range(0,len(frames),5):
        for col,frame in zip(st.columns(5),frames[start:start+5]):
            col.image(frame['frame_path'],caption=f"Frame {frame['frame_number']} | {frame['timestamp_seconds']} s",use_container_width=True)
    st.info('Open Visual Evidence from the sidebar to analyze this registered video. No additional upload is required.')
