import io
import cv2
import ezdxf
import fitz  # PyMuPDF
import numpy as np
import streamlit as st
from skimage.morphology import skeletonize

st.set_page_config(
    page_title="Raster PDF sang DXF",
    page_icon="📐",
    layout="wide"
)

st.title("📐 Chuyển đổi PDF Raster / Ảnh sang DXF")
st.caption("Lõi xử lý 100% Python: PyMuPDF + OpenCV + scikit-image (Centerline) + ezdxf")


@st.cache_data(show_spinner=False)
def load_image_from_upload(file_bytes: bytes, file_ext: str, page_num: int, dpi: int) -> np.ndarray:
    if file_ext == "pdf":
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        page = doc.load_page(page_num)
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        doc.close()
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if pix.n == 3 else img
    else:
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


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
    """Trả về ảnh đen trắng: nét vẽ = 0 (đen), nền = 255 (trắng)."""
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

    if min_area > 0:
        inv = 255 - binary
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = np.zeros(num_labels, dtype=np.uint8)
        keep[1:] = (areas[1:] >= min_area).astype(np.uint8) * 255
        binary = 255 - keep[labels]

    return binary


def trace_skeleton_paths(skel: np.ndarray, min_points: int = 3):
    """Dò chuỗi tọa độ (x, y) từ ảnh skeleton 1-pixel."""
    ys, xs = np.nonzero(skel)
    if len(xs) == 0:
        return []

    pixels = set(zip(xs.tolist(), ys.tolist()))
    neighbors_offset = [
        (-1, -1), (0, -1), (1, -1),
        (-1,  0),          (1,  0),
        (-1,  1), (0,  1), (1,  1)
    ]

    adj = {}
    for p in pixels:
        px, py = p
        adj[p] = [(px + dx, py + dy) for dx, dy in neighbors_offset if (px + dx, py + dy) in pixels]

    visited_edges = set()
    paths = []

    def walk(start, nxt):
        path = [start, nxt]
        visited_edges.add((start, nxt))
        visited_edges.add((nxt, start))
        curr = nxt
        prev = start
        while len(adj[curr]) == 2:
            n1, n2 = adj[curr]
            next_p = n2 if n1 == prev else n1
            if (curr, next_p) in visited_edges:
                break
            visited_edges.add((curr, next_p))
            visited_edges.add((next_p, curr))
            path.append(next_p)
            prev, curr = curr, next_p
        return path

    # 1. Bắt đầu từ các điểm đầu mút (1 lân cận) và ngã giao (>2 lân cận)
    special_nodes = [p for p, nbs in adj.items() if len(nbs) != 2]
    for node in special_nodes:
        for nb in adj[node]:
            if (node, nb) not in visited_edges:
                path = walk(node, nb)
                if len(path) >= min_points:
                    paths.append(path)

    # 2. Xử lý các vòng khép kín còn lại (hình tròn, khung kín)
    for p, nbs in adj.items():
        if len(nbs) == 2:
            for nb in nbs:
                if (p, nb) not in visited_edges:
                    path = walk(p, nb)
                    if len(path) >= min_points:
                        paths.append(path)

    return paths


def convert_to_dxf(
    binary_img: np.ndarray,
    centerline: bool,
    epsilon: float,
    min_path_len: int,
    scale_to_mm: bool,
    dpi: int
):
    """Chuyển ảnh nhị phân sang file DXF (trả về bytes và số đối tượng)."""
    h, _ = binary_img.shape
    fg = (binary_img == 0)  # Nét vẽ là màu đen
    scale = (25.4 / float(dpi)) if (scale_to_mm and dpi > 0) else 1.0

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    entity_count = 0

    if centerline:
        skel = skeletonize(fg)
        raw_paths = trace_skeleton_paths(skel, min_points=min_path_len)

        for path in raw_paths:
            pts = np.array(path, dtype=np.float32).reshape(-1, 1, 2)
            is_closed = (path[0] == path[-1]) and len(path) > 3
            approx = cv2.approxPolyDP(pts, epsilon=epsilon, closed=is_closed)
            dxf_pts = [(float(p[0][0]) * scale, float(h - p[0][1]) * scale) for p in approx]

            if len(dxf_pts) >= 2:
                msp.add_lwpolyline(dxf_pts, close=is_closed)
                entity_count += 1
    else:
        fg_uint8 = fg.astype(np.uint8) * 255
        contours, _ = cv2.findContours(fg_uint8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            if len(cnt) < min_path_len:
                continue
            approx = cv2.approxPolyDP(cnt, epsilon=epsilon, closed=True)
            dxf_pts = [(float(p[0][0]) * scale, float(h - p[0][1]) * scale) for p in approx]

            if len(dxf_pts) >= 2:
                msp.add_lwpolyline(dxf_pts, close=True)
                entity_count += 1

    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode("utf-8"), entity_count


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

# --- THANH ĐIỀU KHIỂN BÊN TRÁI ---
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

    invert = st.checkbox("Đảo màu (nền đen nét trắng)", value=False)
    denoise = st.checkbox("Làm mịn nhẹ trước khi lọc", value=True)
    min_area = st.slider("Xóa hạt bụi nhỏ hơn (pixel)", min_value=0, max_value=100, value=12)

    st.header("3. Thông số Vector hóa")
    mode = st.radio(
        "Chế độ vẽ nét",
        options=["Centerline (Nét đơn - Bản vẽ kỹ thuật)", "Outline (Viền ngoài - Logo/CNC)"]
    )
    is_centerline = mode.startswith("Centerline")

    epsilon = st.slider(
        "Độ mượt / gộp nét thẳng (Epsilon)",
        min_value=0.2, max_value=5.0, value=1.2, step=0.1,
        help="Tăng lên để biến các đoạn răng cưa thành đường thẳng mượt hơn."
    )
    min_path_len = st.slider("Bỏ qua nét ngắn hơn (pixel)", min_value=2, max_value=30, value=4)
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
    st.subheader("Ảnh đen trắng (đưa vào xử lý)")
    st.image(binary_img, use_container_width=True)

st.divider()

# --- NÚT CHUYỂN ĐỔI & TẢI FILE ---
if st.button("🚀 Chuyển đổi sang DXF", type="primary", use_container_width=True):
    with st.spinner("Đang làm mảnh nét và xuất file DXF..."):
        try:
            dxf_bytes, entity_count = convert_to_dxf(
                binary_img=binary_img,
                centerline=is_centerline,
                epsilon=epsilon,
                min_path_len=min_path_len,
                scale_to_mm=scale_to_mm,
                dpi=dpi
            )
            st.success(f"Hoàn tất! Đã tạo file DXF ({entity_count} nét vẽ).")
            st.download_button(
                label="⬇️ Tải file DXF về máy",
                data=dxf_bytes,
                file_name=f"{base_name}.dxf",
                mime="application/dxf",
                use_container_width=True
            )
        except Exception as e:
            st.error(f"Đã xảy ra lỗi: {e}")
