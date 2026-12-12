import streamlit as st
import fitz
from PIL import Image
import os, zipfile, re
import numpy as np
from collections import defaultdict

def get_q_starts(page):
    d = page.get_text("dict")
    starts = []
    mid_x = page.rect.width * 0.5
    for block in d['blocks']:
        if 'lines' not in block: continue
        for line in block['lines']:
            txt = "".join([s['text'] for s in line['spans']]).strip()
            if not txt: continue
            x, y = line['bbox'][0], line['bbox'][1]
            in_left = x < (page.rect.width * 0.16)
            in_right = (mid_x - 25) < x < (mid_x + 60)
            if not (in_left or in_right): continue
            if txt and txt[0].isdigit():
                num = ""
                num_x1 = line['bbox'][2]
                for ch in txt:
                    if ch.isdigit(): num += ch
                    else: break
                if not num or len(txt) <= len(num): continue
                if txt[len(num)] != '.': continue
                if len(txt) > len(num) + 1 and txt[len(num) + 1].isdigit(): continue

                dot_idx = len(num)
                char_count = max(len(txt), 1)
                approx_num_end = x + (line['bbox'][2] - x) * min((dot_idx + 1) / char_count, 0.35)
                for sp in line['spans']:
                    sp_txt = sp['text'].strip()
                    if num in sp_txt or f"{num}." in sp_txt:
                        num_x1 = sp['bbox'][2]
                        break
                else:
                    num_x1 = approx_num_end

                starts.append({
                    'q': int(num),
                    'y': y,
                    'x': x,
                    'num_x1': num_x1,
                    'page': page.number
                })
    uniq, seen = [], set()
    for s in sorted(starts, key=lambda s: (0 if s['x'] < mid_x else 1, s['y'])):
        if s['q'] not in seen:
            uniq.append(s); seen.add(s['q'])
    return uniq

def trim_y_only(img, pad=12, top_extra=24, bottom_extra=22):
    gray = img.convert("L")
    arr = np.array(gray)
    mask = arr < 245
    if not mask.any(): return img
    rows = np.where(mask.any(axis=1))[0]
    y0, y1 = max(0, rows[0] - pad - top_extra), min(gray.height, rows[-1] + pad + bottom_extra)
    return img.crop((0, y0, gray.width, y1))

def apply_uniform_size(img, uniform_width=None, uniform_height=None):
    out = img
    if uniform_width and out.width > 0:
        new_h = max(1, int(out.height * (uniform_width / out.width)))
        out = out.resize((uniform_width, new_h), Image.Resampling.LANCZOS)
    if uniform_height:
        if out.height > uniform_height:
            scale = uniform_height / out.height
            new_w = max(1, int(out.width * scale))
            out = out.resize((new_w, uniform_height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (out.width, uniform_height), "white")
        y_offset = max(0, (uniform_height - out.height) // 2)
        canvas.paste(out, (0, y_offset))
        out = canvas
    return out

def crop_pdf_universal(
    pdf_path,
    out_dir,
    prefix="Q",
    hide_q_number=True,
    q_num_extra_gap=4,
    top_extra_pad=24,
    bottom_extra_pad=22,
    uniform_width=None,
    uniform_height=None,
):
    doc = fitz.open(pdf_path)
    all_starts = []
    for pno in range(len(doc)): all_starts.extend(get_q_starts(doc.load_page(pno)))
    all_starts.sort(key=lambda s: (s['page'], 0 if s['x'] < (doc.load_page(s['page']).rect.width * 0.5) else 1, s['y']))
    page_dict = defaultdict(list)
    for s in all_starts: page_dict[s['page']].append(s)
    os.makedirs(out_dir, exist_ok=True)
    # Purani files delete
    for old_file in os.listdir(out_dir):
        if old_file.endswith(".png"):
            os.remove(os.path.join(out_dir, old_file))
    for s in all_starts:
        pno = s['page']
        page = doc.load_page(pno)
        mid_x = page.rect.width * 0.5
        col = 0 if s['x'] < mid_x else 1
        left_cnt = len([t for t in page_dict[pno] if t['x'] < mid_x])
        right_cnt = len([t for t in page_dict[pno] if t['x'] >= mid_x])
        is_double = left_cnt >= 2 and right_cnt >= 2
        same_col = [t for t in page_dict[pno] if (0 if t['x'] < mid_x else 1) == col and t['y'] > s['y']]
        same_col.sort(key=lambda t: t['y'])
        prev_items = [t for t in page_dict[pno] if (0 if t['x'] < mid_x else 1) == col and t['y'] < s['y']]
        prev_items.sort(key=lambda t: t['y'])
        min_y0 = (prev_items[-1]['y'] + 14) if prev_items else 0
        y0 = max(min_y0, s['y'] - 16)
        y1 = same_col[0]['y'] - 3 if same_col else page.rect.height - 8

        safe_left = (s['num_x1'] + q_num_extra_gap) if hide_q_number else 5
        if is_double:
            if col == 0:
                clip = fitz.Rect(max(5, safe_left), y0, mid_x - 5, y1)
            else:
                clip = fitz.Rect(max(mid_x + 5, safe_left), y0, page.rect.width - 10, y1)
        else:
            clip = fitz.Rect(max(5, safe_left), y0, page.rect.width - 10, y1)

        txt = page.get_text(clip=clip)
        has_complete = any(tok in txt for tok in ["(4)", "(D)", "4)", "D)", "(d)", "d)"])
        pix = page.get_pixmap(dpi=350, clip=clip)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        if not has_complete and col == 0 and not same_col and is_double:
            right_list = sorted([t for t in page_dict[pno] if t['x'] >= mid_x], key=lambda t: t['y'])
            if right_list:
                r_clip = fitz.Rect(mid_x + 5, 0, page.rect.width - 10, right_list[0]['y'] - 4)
                r_txt = page.get_text(clip=r_clip)
                if r_txt.strip() and any(tok in r_txt for tok in ["(1)", "(A)", "1)", "A)"]):
                    r_pix = page.get_pixmap(dpi=350, clip=r_clip)
                    r_img = Image.frombytes("RGB", [r_pix.width, r_pix.height], r_pix.samples)
                    img1 = trim_y_only(img, 12, top_extra_pad, bottom_extra_pad)
                    img2 = trim_y_only(r_img, 12, top_extra_pad, bottom_extra_pad)
                    GAP = 8
                    merged = Image.new("RGB", (max(img1.width, img2.width), img1.height + GAP + img2.height), "white")
                    merged.paste(img1, (0, 0))
                    merged.paste(img2, (0, img1.height + GAP))
                    img = merged
                else:
                    img = trim_y_only(img, 12, top_extra_pad, bottom_extra_pad)
            else:
                img = trim_y_only(img, 12, top_extra_pad, bottom_extra_pad)
        else:
            img = trim_y_only(img, 12, top_extra_pad, bottom_extra_pad)

        img = apply_uniform_size(img, uniform_width, uniform_height)
        img.save(f"{out_dir}/{prefix}{s['q']}.png")

st.set_page_config(page_title="Question Paper Cropper App", page_icon="✂️")
st.title("Question Paper Cropper App")

prefix = st.text_input("PREFIX", value="Q")
hide_q_number = st.checkbox("Question number hide karo (jaise 1.)", value=True)

c1, c2, c3 = st.columns(3)
with c1:
    q_num_extra_gap = st.number_input("Q_NUM_EXTRA_GAP", value=4, step=1)
with c2:
    top_extra_pad = st.number_input("TOP_EXTRA_PAD", value=24, step=2)
with c3:
    bottom_extra_pad = st.number_input("BOTTOM_EXTRA_PAD", value=22, step=2)

u1, u2 = st.columns(2)
with u1:
    uniform_width = st.number_input("UNIFORM_WIDTH (0 = None)", value=0, min_value=0, step=50)
with u2:
    uniform_height = st.number_input("UNIFORM_HEIGHT (0 = None)", value=0, min_value=0, step=50)

uploaded_pdf = st.file_uploader("PDF upload karo", type=["pdf"])

if uploaded_pdf is not None:
    pdf_path = uploaded_pdf.name
    with open(pdf_path, "wb") as f:
        f.write(uploaded_pdf.getbuffer())

    if st.button("Crop & Create ZIP"):
        clean_prefix = prefix.strip().replace("_", "").replace(" ", "")
        if clean_prefix == "":
            clean_prefix = "Q"
        out_dir = "FINAL"
        crop_pdf_universal(
            pdf_path,
            out_dir,
            clean_prefix,
            hide_q_number=hide_q_number,
            q_num_extra_gap=int(q_num_extra_gap),
            top_extra_pad=int(top_extra_pad),
            bottom_extra_pad=int(bottom_extra_pad),
            uniform_width=int(uniform_width) if uniform_width > 0 else None,
            uniform_height=int(uniform_height) if uniform_height > 0 else None,
        )
        zip_path = "FINAL.zip"
        with zipfile.ZipFile(zip_path, 'w') as z:
            file_list = [f for f in os.listdir(out_dir) if f.startswith(clean_prefix)]
            for f in sorted(file_list, key=lambda x: int(re.findall(r'\d+', x)[-1])):
                z.write(os.path.join(out_dir, f), f)

        st.success(f"DONE {len(file_list)} Qs - {clean_prefix}1 se {clean_prefix}{len(file_list)} tak ban gaya!")
        with open(zip_path, "rb") as fp:
            st.download_button("FINAL.zip download karo", data=fp, file_name="FINAL.zip", mime="application/zip")
            
