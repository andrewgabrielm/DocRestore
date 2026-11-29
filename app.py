"""Streamlit demo for comparing document restoration models."""
from pathlib import Path
import base64
import hashlib

import streamlit as st

from docrestore_runtime import (discover_exports, load_models, decode_image,
                                restore_all, png_bytes, run_ocr)

ROOT = Path(__file__).resolve().parent
DEVICE = 'cpu'
LABELS = {'original': 'Original (grayscale)', 'baseline': 'Baseline VAE',
          'residual': 'Residual VAE'}

st.set_page_config(page_title='DocRestore', page_icon='📄', layout='wide')
st.title('DocRestore')
st.caption('Clean up a document image and compare the results')
st.write('DocRestore compares two trained variational autoencoders (VAEs) for removing noise and background marks from printed documents. The Baseline VAE reconstructs the page; the Residual VAE predicts corrections to the original image.')
st.subheader('How to use DocRestore')
st.markdown('''
1. Upload a PNG, JPG, TIFF or BMP image (up to 12 megapixels), or select **Use the exported validation example instead**. For a multipage TIFF, only the first page is used.
2. Click **Restore document** to compare the original, Baseline VAE and Residual VAE images.
3. Under **View a full document**, choose a version and fit the page on screen, or scroll at 100% or 200%. Use **Download PNG** to save a restored image.
4. Click **Extract text from all three versions** to run OCR, then compare the text tabs or use **Download text**. OCR reads English printed text from an image. Choose a page layout in the sidebar and extract again if you change it.
''')
st.caption('Check names, numbers and characters against the original: restoration and OCR can introduce errors. Missing text and severe blur may not be recoverable. Uploads do not train the models.')


@st.cache_resource(show_spinner=False)
def cached_models(folder, device, fingerprint):
    return load_models(folder, device)


def clear_outputs():
    for key in ('input_key', 'restoration', 'ocr_result'):
        st.session_state.pop(key, None)


with st.sidebar:
    st.header('Trained models')
    exports = discover_exports(ROOT)
    folder = exports[0] if exports else None
    st.caption('The latest trained models are loaded automatically.')
    st.divider()
    st.header('OCR settings')
    st.caption('OCR reads English text from a document image so you can copy or download it.')
    psm = st.selectbox('Page layout', [6, 3, 11], format_func=lambda v: {6:'Single text block',3:'Automatic page layout',11:'Sparse text'}[v])
    with st.expander('Guide to page layouts', expanded=True):
        st.markdown('''
- **Single text block:** one paragraph or a simple block of text.
- **Automatic page layout:** a full page with headings, paragraphs or columns.
- **Sparse text:** scattered labels, isolated words or short pieces of text.
''')
        st.write('Click **Extract text from all three versions** after restoring the document or changing the layout.')
        st.caption('Page layout affects OCR only; it does not change the restored images.')

if folder is None or not folder.is_dir():
    clear_outputs()
    st.warning('No complete model export found. Place the trained checkpoints and their exported Python modules in results/<run>/export, then reload the app.')
    st.stop()
try:
    # Changes to model weights or source files invalidate the resource cache.
    fingerprint = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(folder.iterdir()) if p.suffix in {'.pt','.py'})
    with st.spinner('Loading trained models…'):
        loaded = cached_models(str(folder), DEVICE, fingerprint)
except Exception as exc:
    clear_outputs()
    st.error(f'Unable to load the Phase 3 export: {exc}')
    st.stop()

with st.sidebar:
    st.success('Both models loaded')
    for key, item in loaded.items():
        st.write(f"**{LABELS[key]}:** {item['params']:,} parameters; epoch {item['epoch']}; seed {item['seed']}")
    cfg = loaded['residual']['config']
    st.caption(f"Patch {cfg['patch_size']} × {cfg['patch_size']} • stride {cfg['stride']}")

upload = st.file_uploader('Upload a document image', type=['png','jpg','jpeg','tif','tiff','bmp'])
use_sample = st.checkbox('Use the exported validation example instead', value=False, disabled=not (folder/'reload_example.png').is_file())
raw = (folder/'reload_example.png').read_bytes() if use_sample and (folder/'reload_example.png').is_file() else upload.getvalue() if upload else None
if raw is None:
    clear_outputs()
    st.info('Upload an image or select the validation example to begin.')
    st.stop()
try:
    image = decode_image(raw)
except Exception as exc:
    clear_outputs()
    st.error(f'Cannot read image: {exc}')
    st.stop()

# Reset old output whenever the image or model files change.
key = (hashlib.sha256(raw).hexdigest(), str(folder), DEVICE, fingerprint)
if st.session_state.get('input_key') != key:
    st.session_state['input_key'] = key
    st.session_state.pop('restoration', None)
    st.session_state.pop('ocr_result', None)

st.caption(f'Input dimensions: {image.shape[1]} × {image.shape[0]} pixels. Restored output retains these dimensions.')
if st.button('Restore document', type='primary'):
    st.session_state.pop('restoration', None)
    st.session_state.pop('ocr_result', None)
    try:
        with st.spinner('Restoring overlapping image patches…'):
            st.session_state['restoration'] = restore_all(image, loaded, DEVICE)
    except Exception as exc:
        st.error(f'Restoration failed: {exc}. Try a smaller image.')

if 'restoration' not in st.session_state:
    st.image(image, caption='Input preview (grayscale)', width=500)
    st.stop()

images, timings = st.session_state['restoration']
st.subheader('1. Document comparison')
for col, name in zip(st.columns(3), LABELS):
    with col:
        st.markdown(f'**{LABELS[name]}**')
        st.image(images[name], use_container_width=True)
        if name != 'original':
            st.caption(f'Restoration time: {timings[name]:.3f} s (this run)')
            st.download_button('Download PNG', png_bytes(images[name]), file_name=f'{name}_restored.png', mime='image/png', key=f'png_{name}')

st.subheader('2. View a full document')
view_name = st.selectbox('Document to view', list(LABELS), index=2,
                         format_func=lambda name: LABELS[name])
view_size = st.radio('View size', ['Fit whole page', '100%', '200%'], horizontal=True)
st.caption('Scroll inside the viewer at 100% or 200% to inspect the full page. PNG downloads keep the original dimensions.')
# Embed the original PNG: Streamlit image previews may shrink wide images.
full_image = images[view_name]
encoded = base64.b64encode(png_bytes(full_image)).decode('ascii')
display_style = ('max-width:100%;max-height:620px;width:auto;height:auto;'
                 if view_size == 'Fit whole page' else
                 f'width:{full_image.shape[1] * (2 if view_size == "200%" else 1)}px;max-width:none;height:auto;')
st.html(
    f'<div style="width:100%;max-height:650px;overflow:auto" tabindex="0" '
    f'role="region" aria-label="Full document viewer">'
    f'<img alt="{LABELS[view_name]}: complete document" '
    f'src="data:image/png;base64,{encoded}" style="display:block;{display_style}">'
    f'</div>')

st.subheader('3. Inspect character details')
with st.expander('Zoom into the same region in all three images', expanded=True):
    h, w = image.shape
    cw, ch = min(320, w), min(200, h)
    x = st.slider('Horizontal crop position (%)', 0, 100, 50) if w > cw else 0
    y = st.slider('Vertical crop position (%)', 0, 100, 50) if h > ch else 0
    left, top = round((w-cw)*x/100), round((h-ch)*y/100)
    for col, name in zip(st.columns(3), LABELS):
        col.image(images[name][top:top+ch,left:left+cw], caption=LABELS[name], use_container_width=True)

st.subheader('4. OCR comparison')
st.caption('Tesseract reads English text from each image separately. Compare the results against the original document.')
if st.button('Extract text from all three versions'):
    st.session_state.pop('ocr_result', None)
    try:
        with st.spinner('Running OCR…'):
            st.session_state['ocr_result'] = (psm, run_ocr(images, psm))
    except Exception as exc:
        st.error(f'OCR failed: {exc}. Make sure Tesseract and its English language data are installed.')
if 'ocr_result' in st.session_state:
    old_psm, texts = st.session_state['ocr_result']
    if old_psm != psm:
        st.info('OCR layout changed. Extract text again to refresh the results.')
    else:
        for tab, name in zip(st.tabs(list(LABELS.values())), LABELS):
            with tab:
                st.code(texts[name] or '(No text detected)', language=None, wrap_lines=True)
                st.download_button('Download text', texts[name], file_name=f'{name}_ocr.txt', mime='text/plain', key=f'txt_{name}')

with st.expander('About the experiment and limitations'):
    st.write('The Residual VAE learns a signed correction to the input rather than reconstructing the entire image from scratch. Both models have 6,361 trainable parameters and use the same reconstruction and KL objective. The Phase 3 notebook reports lower aggregate image error for the residual model, with mixed OCR results. A single training seed was used.')
    st.write('The app does not know the clean ground truth for arbitrary uploaded documents, so it does not report PSNR, SSIM, CER or WER for these uploads. Displayed times are individual inference timings, not a controlled benchmark. Severe blur, handwriting and unseen document types may not restore reliably.')
