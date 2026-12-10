"""Streamlit demo for comparing document restoration models."""
from pathlib import Path
import base64
import hashlib

import streamlit as st

from docrestore_runtime import (discover_exports, load_models, discover_winner, load_winner,
                                decode_image, restore_all, png_bytes, run_ocr)

ROOT = Path(__file__).resolve().parent
DEVICE = 'cpu'
LABELS = {'original': 'Original (grayscale)', 'baseline': 'Baseline VAE',
          'residual': 'Residual VAE'}
BEST = 'best'  # key of the notebook 05 winning VAE, added to LABELS once it loads

st.set_page_config(page_title='DocRestore', page_icon='📄', layout='wide')
st.title('DocRestore')
st.caption('Clean up a document image and compare the results')
st.write('DocRestore removes noise and background marks from printed documents with variational autoencoders (VAEs). The **Best VAE** is the winner of the full model comparison (notebook 05): a high-resolution-latent VAE whose latent code stays active. The two original models are shown for comparison: the Baseline VAE reconstructs the page; the Residual VAE predicts corrections to the original image.')
st.subheader('How to use DocRestore')
st.markdown('''
1. Upload a PNG, JPG, TIFF or BMP image (up to 12 megapixels), or, where a sample page is available locally, select **Use the exported validation example instead**. For a multipage TIFF, only the first page is used.
2. Click **Restore document** to compare the original with the Best VAE, Baseline VAE and Residual VAE images.
3. Under **View a full document**, choose a version and fit the page on screen, or scroll at 100% or 200%. Use **Download PNG** to save a restored image.
4. Click **Extract text from all versions** to run OCR, then compare the text tabs or use **Download text**. OCR reads English printed text from an image. Choose a page layout in the sidebar and extract again if you change it.
''')
st.caption('Check names, numbers and characters against the original: restoration and OCR can introduce errors. Missing text and severe blur may not be recoverable. Uploads do not train the models.')


@st.cache_resource(show_spinner=False)
def cached_models(folder, winner_folder, device, fingerprint):
    loaded = load_models(folder, device)
    if winner_folder:
        loaded[BEST] = load_winner(winner_folder, device)
    return loaded


def clear_outputs():
    for key in ('input_key', 'restoration', 'ocr_result'):
        st.session_state.pop(key, None)


with st.sidebar:
    st.header('Trained models')
    exports = discover_exports(ROOT)
    folder = exports[0] if exports else None
    winners = discover_winner(ROOT)
    winner_folder = winners[0] if winners else None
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
        st.write('Click **Extract text from all versions** after restoring the document or changing the layout.')
        st.caption('Page layout affects OCR only; it does not change the restored images.')

if folder is None or not folder.is_dir():
    clear_outputs()
    st.warning('No complete model export found. Place the trained checkpoints and their exported Python modules in results/<run>/export, then reload the app.')
    st.stop()
try:
    # Changes to model weights or source files invalidate the resource cache.
    fingerprint = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size)
                        for d in (folder, winner_folder) if d for p in sorted(d.iterdir()) if p.suffix in {'.pt','.py'})
    with st.spinner('Loading trained models…'):
        loaded = cached_models(str(folder), str(winner_folder) if winner_folder else None, DEVICE, fingerprint)
except Exception as exc:
    clear_outputs()
    st.error(f'Unable to load the model exports: {exc}')
    st.stop()

if BEST in loaded:
    # Best VAE first, so it sits next to the original in every comparison.
    LABELS = {'original': LABELS['original'], BEST: f"Best VAE ({loaded[BEST]['name']})",
              **{k: v for k, v in LABELS.items() if k != 'original'}}
    loaded = {BEST: loaded[BEST], **{k: v for k, v in loaded.items() if k != BEST}}

with st.sidebar:
    if BEST in loaded:
        st.success(f'{len(loaded)} models loaded, including the winning VAE')
    else:
        st.warning('Winning VAE not found (results/<run>/export_winner). Run notebook 05 to export it; showing the original two models only.')
    for key, item in loaded.items():
        st.write(f"**{LABELS[key]}:** {item['params']:,} parameters; epoch {item['epoch']}; seed {item['seed']}")
    cfg = loaded['residual']['config']
    st.caption(f"Patch {cfg['patch_size']} × {cfg['patch_size']} • stride {cfg['stride']}")

upload = st.file_uploader('Upload a document image', type=['png','jpg','jpeg','tif','tiff','bmp'])
sample = next((p for p in [folder/'reload_example.png'] + ([winner_folder/'example.png'] if winner_folder else []) if p.is_file()), None)
use_sample = sample is not None and st.checkbox('Use the exported validation example instead', value=False)
raw = sample.read_bytes() if use_sample and sample else upload.getvalue() if upload else None
if raw is None:
    clear_outputs()
    st.info('Upload an image or select the validation example to begin.' if sample else 'Upload a document image to begin.')
    st.stop()
try:
    image = decode_image(raw)
except Exception as exc:
    clear_outputs()
    st.error(f'Cannot read image: {exc}')
    st.stop()

# Reset old output whenever the image or model files change.
key = (hashlib.sha256(raw).hexdigest(), str(folder), str(winner_folder), DEVICE, fingerprint)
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
for col, name in zip(st.columns(len(LABELS)), LABELS):
    with col:
        st.markdown(f'**{LABELS[name]}**')
        st.image(images[name], width='stretch')
        if name != 'original':
            st.caption(f'Restoration time: {timings[name]:.3f} s (this run)')
            st.download_button('Download PNG', png_bytes(images[name]), file_name=f'{name}_restored.png', mime='image/png', key=f'png_{name}')

st.subheader('2. View a full document')
view_name = st.selectbox('Document to view', list(LABELS), index=list(LABELS).index(BEST if BEST in LABELS else 'residual'),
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
with st.expander('Zoom into the same region in all images', expanded=True):
    h, w = image.shape
    cw, ch = min(320, w), min(200, h)
    x = st.slider('Horizontal crop position (%)', 0, 100, 50) if w > cw else 0
    y = st.slider('Vertical crop position (%)', 0, 100, 50) if h > ch else 0
    left, top = round((w-cw)*x/100), round((h-ch)*y/100)
    for col, name in zip(st.columns(len(LABELS)), LABELS):
        col.image(images[name][top:top+ch,left:left+cw], caption=LABELS[name], width='stretch')

st.subheader('4. OCR comparison')
st.caption('Tesseract reads English text from each image separately. Compare the results against the original document.')
if st.button('Extract text from all versions'):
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
    if BEST in loaded:
        b = loaded[BEST]
        st.write(f"The Best VAE ({b['name']}, {b['family']}, {b['params']:,} parameters, seed {b['seed']}) was chosen in notebook 05 by a rule fixed before looking at results: among VAEs whose latent code is actually used in every training seed (latent swap test), pick the lowest validation gradient error. VAEs with a full-resolution bypass were excluded because their latent collapsed. Its validation gradient MAE is {b['val_gradient_mae']:.4f}.")
        summary = winner_folder.parent / 'summary.txt'
        if summary.is_file():
            st.markdown('**Notebook 05 summary (3 seeds, generated holdout pages, 95% bootstrap CIs):**')
            st.code(summary.read_text(), language=None, wrap_lines=True)
    st.write('The Residual VAE learns a signed correction to the input rather than reconstructing the entire image from scratch. The two original VAEs have 6,361 trainable parameters each and use the same reconstruction and KL objective.')
    st.write('The app does not know the clean ground truth for arbitrary uploaded documents, so it does not report PSNR, SSIM, CER or WER for these uploads. Displayed times are individual inference timings, not a controlled benchmark. Severe blur, handwriting and unseen document types may not restore reliably.')
