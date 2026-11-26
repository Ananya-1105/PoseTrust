from io import BytesIO
from datetime import datetime, timezone
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage

def build_report(r):
    out=BytesIO(); styles=getSampleStyleSheet(); navy=colors.HexColor('#191F32'); accent=colors.HexColor('#985E6D')
    styles.add(ParagraphStyle(name='SmallEvidence',fontSize=9,leading=13,textColor=navy,wordWrap='CJK'))
    story=[]
    def p(t,style='BodyText'): story.append(Paragraph(escape(str(t)),styles[style]))
    def heading(t): p(t,'Heading1')
    def table(rows,widths):
        t=Table([[Paragraph(escape(str(v)),styles['SmallEvidence']) for v in row] for row in rows],colWidths=widths,repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E8E3EA')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F5F3F6')]),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7)])); story.append(t); story.append(Spacer(1,12))
    def plot(fig):
        b=BytesIO(); fig.savefig(b,format='png',dpi=150,bbox_inches='tight'); plt.close(fig); b.seek(0); story.append(Image(b,width=480,height=230))
    def photo(a,w=100):
        b=BytesIO(); im=PILImage.fromarray(np.asarray(a,dtype=np.uint8)); im.save(b,format='PNG'); b.seek(0); scale=min(w/im.width,180/im.height); return Image(b,width=im.width*scale,height=im.height*scale)
    p('POSETRUST / FORENSIC INTELLIGENCE','Title'); heading('01 / Investigation summary'); p('Experimental visual evidence report | '+datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'))
    p(r['assessment'],'Heading2'); p('This assessment is an unvalidated sampled-frame screening result, not a determination of authenticity.')
    table([['Evidence field','Recorded value'],['Investigation ID',r.get('evidence_id','Not recorded')],['Registered UTC',r.get('registered_at_utc','Not recorded')],['Filename',r['video_name']],['SHA-256',r.get('sha256','Not recorded')],['Video duration',f"{r['duration_seconds']:.2f} s"],['Frame rate',r['fps']],['Total frames',r['total_video_frames']],['Sampled / valid',f"{r['sampled_frames']} / {r['valid_face_frames']}"],['Face coverage',f"{r['face_coverage']:.1%}"],['Skipped / low sharpness / multiple faces',f"{r['skipped_frames']} / {r['low_quality_frames']} / {r['multiple_face_frames']}"],['Processing time',f"{r['processing_time_seconds']:.2f} s"]],[145,338])
    p('SHA-256 identifies the analyzed input bytes; it does not prove authenticity or establish chain of custody.')
    story.append(PageBreak()); heading('02 / Model comparison')
    summaries=r['model_summary']; rows=[['Model','Mean fake','Median','Maximum','Fake frames']]
    for s in summaries.values(): rows.append([s['model'],*[f"{s[k]:.2%}" for k in ('mean_fake_score','median_fake_score','maximum_fake_score')],f"{s['fake_predicted_frames']}/{s['analyzed_frames']}"])
    table(rows,[143,80,80,80,100]); p('Scores are not calibrated forensic probabilities. Model disagreement should prompt further investigation.')
    if summaries:
        fig,ax=plt.subplots(figsize=(8,3.5)); ax.barh([s['model'] for s in summaries.values()],[s['mean_fake_score'] for s in summaries.values()],color='#494E6B'); ax.set_xlim(0,1); ax.axvline(.5,linestyle='--',color='#985E6D'); ax.set_xlabel('Mean fake score'); fig.tight_layout(); plot(fig)
        scores=[s['mean_fake_score'] for s in summaries.values()]; p('Model disagreement: '+('Present across the 0.5 threshold.' if min(scores)<.5<=max(scores) else 'No threshold disagreement among available models; this does not establish authenticity.'))
    else: p('No valid facial evidence was available.')
    story.append(PageBreak()); heading('03 / Temporal evidence')
    records=r['frame_results']; good=[x for x in records if x['status']=='analyzed']; keys=list(summaries)
    if good:
        fig,ax=plt.subplots(figsize=(8,3.5))
        for k in keys: ax.plot([x['timestamp_seconds'] for x in good],[x['predictions'][k]['fake_score'] for x in good],marker='o',label=k)
        ax.set_ylim(0,1); ax.set_xlabel('Timestamp (s)'); ax.set_ylabel('Fake score'); ax.legend(fontsize=8); fig.tight_layout(); plot(fig)
    rows=[['Frame','Time (s)','Status','Sharpness']+keys]
    for x in records: rows.append([x['frame_index'],x['timestamp_seconds'],x['status'],f"{x['blur_score']:.1f}" if 'blur_score' in x else '-']+[f"{x['predictions'][k]['fake_score']:.3f}" if k in x.get('predictions',{}) else '-' for k in keys])
    table(rows,[45,48,110,65]+([215/len(keys)]*len(keys) if keys else []))
    story.append(PageBreak()); heading('04 / Facial evidence and frequency views')
    previews=r.get('previews',[])
    from modules.fft_features import compute_fft_spectrum
    for x in previews[:6]:
        fig,ax=plt.subplots(figsize=(2,2)); ax.imshow(compute_fft_spectrum(PILImage.fromarray(x['face']))['log_magnitude'],cmap='magma'); ax.axis('off'); b=BytesIO(); fig.savefig(b,format='png',dpi=120,bbox_inches='tight',pad_inches=0); plt.close(fig); b.seek(0)
        story.append(KeepTogether([Paragraph(f"Frame {x['frame_index']} | {x['timestamp_seconds']:.2f} s | EfficientNet: {escape(x['prediction'])}",styles['BodyText']),Table([[photo(x['image'],180),photo(x['face'],100),Image(b,width=100,height=100)],['Annotated frame','Face crop','FFT log spectrum']],colWidths=[203,140,140]),Spacer(1,12)]))
    if not previews: p('No extracted faces available.')
    p(f'Gallery includes up to six of {len(previews)} analyzed face previews. FFT plots describe spectral content, not causal attribution.')
    story.append(PageBreak()); heading('05 / Methodology and limitations')
    for t in ['Uniform sampling of decoded video frames; YuNet face detection at threshold 0.7; largest detected face with crop margin and 128 x 128 RGB resize.','EfficientNet-B0 is the primary detector. Optional research models use frozen ViT-B/16 embeddings, 312 FFT features and concatenated 1,080-dimensional features with logistic regression.','Mean sampled face score is screened at 0.5; fewer than three valid faces or coverage below 50% gives insufficient evidence. This rule has not been validated at video level.','Held-out facial image research results (5,514 images): EfficientNet accuracy 97.71%; frozen ViT 83.51%; FFT 76.30%; ViT + FFT 84.64%. These are not video accuracy measurements.','CPU ViT and reconstructed FFT numerical parity remain unverified. Largest-face selection does not establish identity consistency. Source-domain shift, compression and crop differences can affect scores.','Pose dynamics, audio analysis, trained multimodal fusion and attribution are not included in this report. Verify provenance and seek independent corroboration before drawing conclusions.']: p(t)
    def footer(c,d):
        c.setStrokeColor(accent); c.line(50,45,545,45); c.setFont('Helvetica',8); c.setFillColor(navy); c.drawString(50,31,'POSETRUST  /  RESEARCH PROTOTYPE'); c.drawRightString(545,31,f'Page {d.page}')
    SimpleDocTemplate(out,pagesize=A4,leftMargin=50,rightMargin=50,topMargin=42,bottomMargin=60,title='PoseTrust Visual Evidence Report').build(story,onFirstPage=footer,onLaterPages=footer)
    return out.getvalue()
