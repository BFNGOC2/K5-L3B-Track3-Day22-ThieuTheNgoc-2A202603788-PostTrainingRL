# Báo cáo Day 22

| Mục | Nội dung |
|---|---|
| 1 · Môi trường | Fork BFNGOC2/K5-L3B-Track3-Day22-ThieuTheNgoc-2A202603788-PostTrainingRL. Kiểm tra CPU trên Windows, Python 3.13.13 (results/preflight.json). GPU và TRL: CHƯA ĐO, chờ run Colab. |
| 2 · Dữ liệu | Seed 22, G = 8. DAPO chọn 240 ID từ các bài base đúng 1–7 trong 8 lượt, ưu tiên gần 4 và luân phiên qua các họ. Dự đoán zero-std GRPO 42,27%, DAPO 2,77% (trung bình theo ID của từng pool trong results/calibration.json). |
| 3 · Trace và train | CHƯA ĐO, chờ log Colab. Với num_iterations=2, cùng một rollout được dùng cho hai update. Update đầu bắt đầu từ policy đã sinh rollout nên ratio gần 1. Update sau có thể có ratio lệch khỏi 1 và kích hoạt clipping. |
| 4 · Đánh giá | CHƯA ĐO pass@1, pass@4, CI, format rate và quyết định giữa base, GRPO và DAPO vì chưa có kết quả Colab. CI bootstrap phản ánh biến thiên khi lấy lại mẫu bài trong từng họ, còn so sánh GRPO/DAPO thay đổi nhiều thành phần cùng lúc nên không xác định được tác dụng riêng của từng thành phần. |
| 5 · Kiểm tra verifier | Trên 40 ca âm trong data/hack_bank.jsonl, FPR weak là 25/40 (62,5%), FPR C1 là 0/40. NEW_EXPLOIT trong student_tests dùng dòng xác suất có số mũ -12 sau đáp số sai. Verifier yếu đọc số mũ làm đáp án. Cách vá là yêu cầu một dòng cuối duy nhất khớp hợp đồng C1 và loại completion bị cắt. Dòng hợp lệ `Đáp số: -12` vẫn được nhận. Score inflation theo họ trên held-out: CHƯA ĐO, chờ GPU. |
| 6 · Bonus | Không làm. |
