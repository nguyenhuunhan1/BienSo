import cv2 as cv
import numpy as np
import easyocr
import os

def crop_plate(img, x, y, w, h, pad=10):
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img.shape[1])
    y2 = min(y + h + pad, img.shape[0])
    return img[y1:y2, x1:x2]

def preprocess_plate(plate_img):
    h, w = plate_img.shape[:2]
    # Tránh lỗi ảnh trống
    if h == 0 or w == 0:
        return np.zeros((1, 1), dtype=np.uint8) 
        
    scale = 60.0 / h if h < 60 else 1.0
    resize = cv.resize(plate_img, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
    gray = cv.cvtColor(resize, cv.COLOR_BGR2GRAY)
    
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    denoised = cv.fastNlMeansDenoising(binary, h=10)
    return denoised

def main():
    # Gắn trực tiếp file test.mp4 trong code theo ý bạn
    video_path = 'test.mp4' 
    
    if not os.path.exists(video_path):
        print(f"Lỗi: Không tìm thấy file video tại: {video_path}")
        print("Vui lòng đảm bảo bạn đã chép file test.mp4 vào cùng thư mục với code.")
        return

    print("Đang khởi tạo EasyOCR Reader...")
    reader = easyocr.Reader(['en'], gpu=True) 
    
    cap = cv.VideoCapture(video_path)
    
    # Lấy thông số khung hình FPS
    fps = cap.get(cv.CAP_PROP_FPS)
    print(f"Bắt đầu phát video (FPS: {fps}). Nhấn 'q' để thoát.")

    frame_count = 0
    # ==========================
    # CẤU HÌNH BỎ QUA KHUNG HÌNH CHỐNG LAG
    # Vì AI OCR đọc rất nặng. Nếu chạy mọi frame hình thì video sẽ cực kì giật (1-2 FPS)
    # Ta sẽ chỉ bắt AI chạy xử lý mỗi 5 khung hình 1 lần, các khung hình xen kẽ sẽ hiện thị lại kết quả cũ.
    # ==========================
    process_every_n_frames = 5 
    last_detected_results = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Đã phát hết video.")
            break
            
        frame_count += 1
        display_frame = frame.copy()
        
        # Chỉ quét tìm contours và chạy OCR vào các khung hình chẵn theo bội số n
        if frame_count % process_every_n_frames == 0:
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            blurred = cv.GaussianBlur(gray, (5, 5), 0)
            edges = cv.Canny(blurred, 30, 200)

            kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
            closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)

            contours, _ = cv.findContours(closed.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

            candidate_plates = []
            img_size = frame.shape[0] * frame.shape[1] 

            for cnt in contours:
                x, y, w, h = cv.boundingRect(cnt)
                aspect_ratio = w / h
                area_ratio = (w * h) / img_size
                
                # Điều kiện kiểm tra tỷ lệ
                if (1.2 < aspect_ratio < 6.0) and (0.005 < area_ratio < 0.15):
                    candidate_plates.append((x, y, w, h))

            new_detected_results = []
            for (x, y, w, h) in candidate_plates:
                plate_img = crop_plate(frame, x, y, w, h)
                try:
                    plate_ready = preprocess_plate(plate_img)
                    # Quét chữ trong cái biển
                    result = reader.readtext(plate_ready, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', detail=1)
                    
                    text_combined = ""
                    for (bbox, text, conf) in result:
                        text_combined += text + " "
                    
                    if text_combined.strip():
                        new_detected_results.append((x, y, w, h, text_combined.strip()))
                except Exception as e:
                    pass
            
            # Cập nhật kết quả vào danh sách cũ để các frame sau dùng
            last_detected_results = new_detected_results

        # Vẽ kết quả (vùng bounding box và text) lên frame
        for (x, y, w, h, text) in last_detected_results:
            cv.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv.putText(display_frame, text, (x, y - 10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Mở cửa số phát Video
        cv.imshow("Nhan dien Bien So - Video", display_frame)
        
        # Bắt sự kiện thoát khi ấn 'q' (Delay 1ms giữa mỗi frame. Tăng số delay nếu video chạy nhanh quá)
        if cv.waitKey(1) & 0xFF == ord('q'):
            print("Đã đóng video qua lệnh phím.")
            break

    # Giải phóng memory
    cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()
