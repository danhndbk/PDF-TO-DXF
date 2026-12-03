import os
import shutil
import subprocess
import tempfile
import cv2
import ezdxf
from ezdxf import recover
from ezdxf.math import Matrix44
import fitz  # PyMuPDF
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Raster PDF sang DXF (Autotrace)",
    page_icon="📐",
    layout="wide"
)

st.title("📐 Chuyển đổi PDF Raster / Ảnh sang DXF")
st.caption("Sử dụng lõi PyMuPDF + OpenCV + Autotrace (Centerline) + ezdxf")

# Kiểm tra Autotrace trên hệ thống
if shutil.which("autotrace") is None:
    st.error(
        "Không tìm thấy công cụ `autotrace` trên server. "
        "Hãy đảm bảo bạn đã tạo file `packages.txt` có chứa dòng `autotrace` trên GitHub."
    )
    st.stop()


@st.cache_data(show_spinner=False)
def load_image_from_upload(file_bytes: bytes, file_ext: str, page_num: int, dpi: int) -> np.ndarray:
    """Đọc ảnh từ file PDF hoặc file ảnh thường, trả về ảnh BGR (OpenCV)."""
    if file_ext == "pdf":
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        page = doc.load_page(page_num)
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        doc.close()
        if pix.n == 3:
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img
    else:
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img


def get_pdf_page_count(file_bytes: bytes) -> int:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    count = len(doc)
    doc.close()
    return count


def preprocess_image(
    img_bgr: np.ndarray,
    use_adaptive: bool,
    thresh_val: int,
    adaptive_c: int,
    invert: bool,
    min_area: int,
    denoise: bool
) -> np.ndarray:
    """Tiền xử lý ảnh ra dạng đen trắng sạch (nét đen = 0, nền trắng = 255)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if denoise:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

    if use_adaptive:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 25, adaptive_c
        )
    else:
        _, binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)

    if invert:
        binary = 255 - binary

    # Lọc bụi / nhiễu hạt bằng Connected Components
    if min_area > 0:
        inv = 255 - binary  # Đảo để nét vẽ là foreground (255)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = np.zeros(num_labels, dtype=np.uint8)
        keep[1:] = (areas[1:] >= min_area).astype(np.uint8) * 255
        cleaned_inv = keep[labels]
        binary = 255 - cleaned_inv

    return binary


def convert_to_dxf(
    binary_img: np.ndarray,
    centerline: bool,
    line_threshold: float,
    despeckle_level: int,
    filter_iterations: int,
    corner_threshold: int,
    scale_to_mm: bool,
    dpi: int
):
    """Lưu ảnh BMP, gọi Autotrace xuất DXF và scale lại bằng ezdxf."""
    with tempfile.TemporaryDirectory() as tmpdir:
        bmp_path = os.path.join(tmpdir, "input.bmp")
        raw_dxf_path = os.path.join(tmpdir, "raw.dxf")
        final_dxf_path = os.path.join(tmpdir, "final.dxf")

        # Lưu BMP 24-bit để Autotrace đọc ổn định nhất
        bmp_rgb = cv2.cvtColor(binary_img, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(bmp_path, bmp_rgb)

        cmd = [
            "autotrace",
            "-color-count", "2",
            "-background-color", "FFFFFF",
            "-despeckle-level", str(despeckle_level),
            "-despeckle-tightness", "2.0",
            "-filter-iterations", str(filter_iterations),
            "-line-threshold", str(line_threshold),
            "-corner-threshold", str(corner_threshold),
            "-output-format", "dxf",
            "-output-file", raw_dxf_path,
            bmp_path
        ]
        if centerline:
            cmd.insert(1, "-centerline")

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0 or not os.path.exists(raw_dxf_path):
            raise RuntimeError(f"Autotrace lỗi: {proc.stderr or 'Không tạo được file DXF'}")

        entity_count = 0
        output_path = raw_dxf_path

        # Hậu xử lý: Quy đổi từ pixel sang milimet và làm sạch cấu trúc DXF
        try:
            doc, _ = recover.readfile(raw_dxf_path)
            msp = doc.modelspace()
            entity_count = len(msp)

            if scale_to_mm and dpi > 0:
                scale_factor = 25.4 / float(dpi)
                matrix = Matrix44.scale(scale_factor, scale_factor, 1.0)
                for entity in msp:
                    try:
                        entity.transform(matrix)
                    except Exception:
                        pass

            doc.saveas(final_dxf_path)
            output_path = final_dxf_path
        except Exception:
            # Nếu ezdxf gặp cấu trúc lạ, trả về trực tiếp file gốc từ Autotrace
            output_path = raw_dxf_path

        with open(output_path, "rb") as f:
            dxf_bytes = f.read()

        return dxf_bytes, entity_count


# --- GIAO DIỆN UPLOAD ---
uploaded_file = st.file_uploader(
    "Tải lên file PDF (scan/raster) hoặc ảnh (PNG, JPG, BMP)",
    type=["pdf", "png", "jpg", "jpeg", "bmp"]
)

if uploaded_file is None:
    st.info("Hãy tải lên một bản vẽ để bắt đầu điều chỉnh thông số và xuất file DXF.")
    st.stop()

file_bytes = uploaded_file.getvalue()
file_ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
base_name = uploaded_file.name.rsplit(".", 1)[0]

# --- THANH ĐIỀU KHIỂN BÊN TRÁI (SIDEBAR) ---
with st.sidebar:
    st.header("1. Đầu vào")
    page_num = 0
    if file_ext == "pdf":
        total_pages = get_pdf_page_count(file_bytes)
        if total_pages > 1:
            page_num = st.number_input("Chọn trang PDF", min_value=1, max_value=total_pages, value=1) - 1
    dpi = st.slider("Độ phân giải render (DPI)", min_value=150, max_value=400, value=300, step=50)

    st.header("2. Lọc ảnh đen trắng")
    use_adaptive = st.checkbox("Ngưỡng thích ứng (ảnh chụp tối góc)", value=False)
    if use_adaptive:
        adaptive_c = st.slider("Độ nhạy nền (C)", min_value=2, max_value=30, value=10)
        thresh_val = 180
    else:
        thresh_val = st.slider("Ngưỡng sáng/tối (Threshold)", min_value=30, max_value=245, value=180)
        adaptive_c = 10

    invert = st.checkbox("Đảo màu (bản vẽ nền đen nét trắng)", value=False)
    denoise = st.checkbox("Làm mịn nhẹ trước khi lọc", value=True)
    min_area = st.slider("Xóa hạt bụi nhỏ hơn (pixel)", min_value=0, max_value=100, value=12)

    st.header("3. Thông số Autotrace")
    mode = st.radio(
        "Chế độ vẽ nét",
        options=["Centerline (Nét đơn - Bản vẽ kỹ thuật)", "Outline (Viền ngoài - Logo/CNC)"]
    )
    is_centerline = mode.startswith("Centerline")

    line_threshold = st.slider(
        "Độ ưu tiên đường thẳng (Line Threshold)",
        min_value=0.5, max_value=5.0, value=1.5, step=0.1,
        help="Số càng lớn càng nắn các đoạn cong nhẹ thành đường thẳng."
    )
    despeckle_level = st.slider("Lọc nhiễu Autotrace", min_value=0, max_value=20, value=6)
    filter_iterations = st.slider("Độ mượt nét (Filter Iterations)", min_value=0, max_value=10, value=3)
    corner_threshold = st.slider("Độ sắc góc (Corner Threshold)", min_value=60, max_value=150, value=100)
    scale_to_mm = st.checkbox("Tự quy đổi tỷ lệ sang milimet (mm)", value=True)

# --- XỬ LÝ VÀ XEM TRƯỚC ---
with st.spinner("Đang đọc và lọc ảnh..."):
    img_bgr = load_image_from_upload(file_bytes, file_ext, page_num, dpi)
    binary_img = preprocess_image(
        img_bgr, use_adaptive, thresh_val, adaptive_c, invert, min_area, denoise
    )

col1, col2 = st.columns(2)
with col1:
    st.subheader("Ảnh gốc")
    st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

with col2:
    st.subheader("Ảnh đen trắng (đưa vào Autotrace)")
    st.image(binary_img, use_container_width=True)

st.divider()

# --- NÚT CHUYỂN ĐỔI & TẢI FILE ---
if st.button("🚀 Chuyển đổi sang DXF", type="primary", use_container_width=True):
    with st.spinner("Autotrace đang dò nét và xuất file DXF..."):
        try:
            dxf_bytes, entity_count = convert_to_dxf(
                binary_img=binary_img,
                centerline=is_centerline,
                line_threshold=line_threshold,
                despeckle_level=despeckle_level,
                filter_iterations=filter_iterations,
                corner_threshold=corner_threshold,
                scale_to_mm=scale_to_mm,
                dpi=dpi
            )
            st.success(f"Hoàn tất! Đã tạo file DXF ({entity_count} đối tượng CAD).")
            st.download_button(
                label="⬇️ Tải file DXF về máy",
                data=dxf_bytes,
                file_name=f"{base_name}.dxf",
                mime="application/dxf",
                use_container_width=True
            )
        except subprocess.TimeoutExpired:
            st.error("Quá thời gian xử lý (90s). Hãy giảm DPI xuống 200 hoặc tăng mức xóa bụi.")
        except Exception as e:
            st.error(f"Đã xảy ra lỗi: {e}")
