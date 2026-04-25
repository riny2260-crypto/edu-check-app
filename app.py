import streamlit as st
from supabase import create_client, Client
import pandas as pd
import easyocr
from PIL import Image
import numpy as np
import re
import fitz

# [1] Supabase 설정
url = st.secrets["supabase"]["url"]
key = st.secrets["supabase"]["key"]
supabase: Client = create_client(url, key)


@st.cache_resource
def load_ocr_model():
    return easyocr.Reader(['ko', 'en'])


st.set_page_config(page_title="이수증 제출 시스템", layout="wide")
st.title("🛡️ 이수증 제출 시스템 ")


def get_db_data():
    try:
        response = supabase.table("teacher_list").select("*").execute()
        df = pd.DataFrame(response.data)
        if not df.empty:
            df['is_submitted'] = df['is_submitted'].fillna(False)
        return df, None
    except Exception as e:
        return pd.DataFrame(), str(e)


teacher_df, error_msg = get_db_data()

# [메인 로직]
if not teacher_df.empty:
    st.subheader("📊 실시간 제출 현황")
    # ... (현황판 수치 계산 로직은 동일하여 중략) ...
    total = len(teacher_df)
    done = len(teacher_df[teacher_df['is_submitted'] == True])
    st.metric("제출 현황", f"{done} / {total}명 완료")
    st.divider()

    uploaded_files = st.file_uploader("이수증 업로드", type=['pdf', 'jpg', 'png'], accept_multiple_files=True)

    if uploaded_files:
        reader = load_ocr_model()
        results = []

        for uploaded_file in uploaded_files:
            with st.spinner(f"'{uploaded_file.name}' 정밀 분석 중..."):
                try:
                    # PDF 고화질 변환
                    if uploaded_file.type == "application/pdf":
                        pdf_bytes = uploaded_file.read()
                        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                        page = doc.load_page(0)
                        pix = page.get_pixmap(matrix=fitz.Matrix(3, 3))
                        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    else:
                        image = Image.open(uploaded_file)

                    image_np = np.array(image)
                    ocr_results = reader.readtext(image_np, detail=1)

                    all_texts = [res[1] for res in ocr_results]
                    full_text_cleaned = "".join(all_texts).replace(" ", "")

                    final_match = "미확인"

                    # --- 전략 1: 위치 추적 (성명 레이블 옆 탐색) ---
                    name_label_box = None
                    for (bbox, text, prob) in ocr_results:
                        clean_text = re.sub(r'[^가-힣]', '', text)
                        if any(k in clean_text for k in ['성명', '이름']):
                            name_label_box = bbox
                            break

                    if name_label_box:
                        label_y = (name_label_box[0][1] + name_label_box[2][1]) / 2
                        label_x_r = name_label_box[1][0]
                        for (bbox, text, prob) in ocr_results:
                            txt_clean = re.sub(r'[^가-힣]', '', text)
                            if 2 <= len(txt_clean) <= 4 and txt_clean not in ['성명', '이름']:
                                txt_y = (bbox[0][1] + bbox[2][1]) / 2
                                # 같은 줄에 있는 글자 탐색
                                if abs(label_y - txt_y) < 50:
                                    # 명단과 대조 (유사도 2글자 이상)
                                    for real_name in teacher_df['name'].values:
                                        if sum(1 for a, b in zip(txt_clean[:3], real_name[:3]) if a == b) >= 2:
                                            final_match = real_name
                                            break
                            if final_match != "미확인": break

                    # --- 전략 2: 전체 텍스트 브루트 포스 (위치 추적 실패 시) ---
                    if final_match == "미확인":
                        for real_name in teacher_df['name'].values:
                            # 텍스트 덩어리들을 하나씩 검사
                            for detected_text in all_texts:
                                d_clean = re.sub(r'[^가-힣]', '', detected_text)
                                if len(d_clean) >= 2:
                                    # 명단 이름이 포함되어 있거나 유사한지 확인
                                    if real_name in d_clean or sum(
                                            1 for a, b in zip(d_clean[:3], real_name[:3]) if a == b) >= 2:
                                        final_match = real_name
                                        break
                            if final_match != "미확인": break

                    # DB 업데이트 및 결과 출력
                    if final_match != "미확인":
                        supabase.table("teacher_list").update({"is_submitted": True}).eq("name", final_match).execute()
                        status = f"✅ {final_match} 선생님 확인"
                    else:
                        status = "❓ 인식 실패"
                        with st.expander(f"🔍 '{uploaded_file.name}' 진단 로그"):
                            st.write(f"추출된 모든 텍스트: {', '.join(all_texts)}")

                    results.append({"파일명": uploaded_file.name, "인식 성명": final_match, "결과": status})

                except Exception as e:
                    st.error(f"오류: {e}")

        if results:
            st.table(pd.DataFrame(results))
            if st.button("새로고침"): st.rerun()