import streamlit as st
from supabase import create_client, Client
import pandas as pd
import easyocr
from PIL import Image
import numpy as np
import re
import fitz  # PyMuPDF

# 1. Supabase 설정 (Secrets 연동)
# 스트림릿 클라우드 Settings > Secrets에 반드시 [supabase] 섹션이 있어야 합니다.
url = st.secrets["supabase"]["url"]
key = st.secrets["supabase"]["key"]
supabase: Client = create_client(url, key)


# 2. OCR 모델 설정 (메모리 최적화 버전)
@st.cache_resource
def load_ocr_model():
    # 클라우드 서버의 자원 제한을 고려하여 gpu=False를 명시적으로 설정합니다.
    return easyocr.Reader(['ko', 'en'], gpu=False)


# 페이지 기본 설정
st.set_page_config(page_title="이수증 취합 시스템", layout="wide", page_icon="🛡️")
st.title("🛡️ 이수증 자동 제출 시스템")
st.caption("이수증을 업로드하면 AI가 성명을 인식하여 실시간 현황판에 반영합니다.")


# 3. 데이터베이스 로드 함수
def get_db_data():
    try:
        # 테이블 이름이 'teacher_list'인지 확인해 주세요.
        response = supabase.table("teacher_list").select("*").execute()
        df = pd.DataFrame(response.data)
        if not df.empty:
            # NULL 값(None)을 미제출(False)로 자동 변환
            df['is_submitted'] = df['is_submitted'].fillna(False)
        return df, None
    except Exception as e:
        return pd.DataFrame(), str(e)


teacher_df, error_msg = get_db_data()

if error_msg:
    st.error(f"⚠️ DB 연결 오류: {error_msg}")

# 4. 실시간 현황판 UI
if not teacher_df.empty:
    st.subheader("📊 실시간 제출 현황")
    total = len(teacher_df)
    done = len(teacher_df[teacher_df['is_submitted'] == True])
    unsubmitted = teacher_df[teacher_df['is_submitted'] == False]['name'].tolist()

    col1, col2, col3 = st.columns(3)
    col1.metric("총 인원", f"{total}명")
    col2.metric("제출 완료", f"{done}명")
    progress = (done / total * 100) if total > 0 else 0
    col3.metric("제출률", f"{progress:.1f}%")

    if unsubmitted:
        st.error(f"❌ 미제출자 ({len(unsubmitted)}명): {', '.join(unsubmitted)}")
    else:
        st.success("🎉 모든 선생님이 제출을 완료하셨습니다!")

    st.divider()

    # 5. 파일 업로드 및 분석 엔진
    st.subheader("📸 이수증 업로드")
    uploaded_files = st.file_uploader("이수증 파일(PDF, JPG, PNG)을 선택하세요.",
                                      type=['pdf', 'jpg', 'jpeg', 'png'],
                                      accept_multiple_files=True)

    if uploaded_files:
        reader = load_ocr_model()
        process_log = []

        for uploaded_file in uploaded_files:
            with st.spinner(f"'{uploaded_file.name}' 정밀 분석 중..."):
                try:
                    # PDF -> 이미지 변환 (해상도 최적화 Matrix 2.5)
                    if uploaded_file.type == "application/pdf":
                        pdf_bytes = uploaded_file.read()
                        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                        page = doc.load_page(0)
                        pix = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5))
                        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    else:
                        image = Image.open(uploaded_file)

                    image_np = np.array(image)
                    ocr_results = reader.readtext(image_np, detail=1)

                    all_detected_texts = [res[1] for res in ocr_results]
                    final_match = "미확인"

                    # --- 전략 1: 위치 기반 탐색 (성명 레이블 옆) ---
                    label_box = None
                    for (bbox, text, prob) in ocr_results:
                        clean_t = re.sub(r'[^가-힣]', '', text)
                        if any(k in clean_t for k in ['성명', '이름']):
                            label_box = bbox
                            break

                    if label_box:
                        label_y = (label_box[0][1] + label_box[2][1]) / 2
                        label_x_r = label_box[1][0]
                        for (bbox, text, prob) in ocr_results:
                            t_clean = re.sub(r'[^가-힣]', '', text)
                            if 2 <= len(t_clean) <= 4 and t_clean not in ['성명', '이름']:
                                t_y = (bbox[0][1] + bbox[2][1]) / 2
                                # 같은 줄에 있으면서 우측에 있는 텍스트 후보
                                if abs(label_y - t_y) < 50 and bbox[0][0] >= label_x_r - 20:
                                    # 명단과 유사도 대조 (3글자 중 2글자 일치 시 인정)
                                    for real_name in teacher_df['name'].values:
                                        if sum(1 for a, b in zip(t_clean[:3], real_name[:3]) if a == b) >= 2:
                                            final_match = real_name
                                            break
                            if final_match != "미확인": break

                    # --- 전략 2: 전체 텍스트 훑기 (위치 탐색 실패 시) ---
                    if final_match == "미확인":
                        for real_name in teacher_df['name'].values:
                            for det_text in all_detected_texts:
                                det_clean = re.sub(r'[^가-힣]', '', det_text)
                                if real_name in det_clean or (len(det_clean) >= 2 and sum(
                                        1 for a, b in zip(det_clean[:3], real_name[:3]) if a == b) >= 2):
                                    final_match = real_name
                                    break
                            if final_match != "미확인": break

                    # 결과 처리 및 DB 업데이트
                    if final_match != "미확인":
                        supabase.table("teacher_list").update({"is_submitted": True}).eq("name", final_match).execute()
                        status = f"✅ {final_match} 선생님 이수증 확인"
                    else:
                        status = "❓ 이름 인식 실패"
                        with st.expander(f"🔍 '{uploaded_file.name}' 분석 로그 보기"):
                            st.write(f"읽어들인 텍스트: {', '.join(all_detected_texts)}")

                    process_log.append({"파일명": uploaded_file.name, "인식 성명": final_match, "결과": status})

                except Exception as e:
                    st.error(f"파일 처리 중 오류: {e}")

        if process_log:
            st.table(pd.DataFrame(process_log))
            if st.button("현황 업데이트(새로고침)"):
                st.rerun()

    # 6. 하단 전체 명단 상세 보기
    with st.expander("전체 명단 상세보기"):
        display_df = teacher_df[['name', 'is_submitted']].copy()
        display_df['is_submitted'] = display_df['is_submitted'].replace({True: "✅ 제출완료", False: "❌ 미제출"})
        display_df.columns = ['성명', '제출상태']
        st.dataframe(display_df, use_container_width=True)

else:
    st.warning("등록된 명단이 없습니다. Supabase 테이블을 확인해 주세요.")
