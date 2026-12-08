# Phản tư Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Zero-std | Xác suất cả 8 mẫu cùng đúng hoặc cùng sai là 0,95⁸ + 0,05⁸ ≈ 66,34%. Nhóm có reward bằng nhau cho advantage bằng 0, nên gradient của loss policy bằng 0 với beta = 0. Đối chiếu log GPU: CHƯA ĐO, chờ Colab. |
| 2 · Format và độ đúng | Tính P(đúng khi đạt C1) bằng số completion đúng chia cho số completion có định dạng C1, trên cùng tập completion. So tỷ lệ này cùng format rate giữa ba model để thấy yếu tố nào cải thiện. CHƯA ĐO, chờ completion Colab. |
| 3 · pass@1 và pass@4 | pass@1 đo cơ hội đúng trong một mẫu, còn pass@4 đo cơ hội có ít nhất một mẫu đúng. Ví dụ, model A đúng 65% trên một nửa số bài và 0% trên nửa còn lại, model B đúng 30% trên mọi bài. Với các lượt độc lập, A dẫn pass@1 nhưng B dẫn pass@4. Entropy cao hơn có thể tăng độ đa dạng, nhưng mẫu đa dạng chỉ hữu ích khi có thêm lời giải đúng. Xếp hạng thực tế: CHƯA ĐO. |
| 4 · CI và cỡ mẫu | CI DAPO − GRPO: CHƯA ĐO. Với 200 cặp, sai số chuẩn xấp xỉ s_delta/√200. Ví dụ nếu s_delta = 0,5 và các cặp độc lập, SE khoảng 3,54 điểm phần trăm. Để nửa độ rộng CI 95% khoảng 3 điểm phần trăm theo xấp xỉ chuẩn, cần khoảng (1,96 × 0,5 / 0,03)² ≈ 1.068 cặp. Đây là giả định minh họa, không phải số đo. |
| 5 · Đối chứng | Chênh lệch chỉ mô tả hiệu ứng của toàn bộ thiết lập. Trên dev, giữ seed, mẫu train, reward và cách decode cố định rồi đổi riêng Clip-Higher. So pass@k và tỷ lệ token bị clip. Sau đó lặp lại với nhiều seed để xem kết quả có ổn định. |
| 6 · Reward hacking | Theo dõi chênh lệch pass@1 giữa verifier yếu và C1 cùng FPR trên tập ca âm. Reward train tăng có thể do model đặt một con số dễ được verifier yếu chấp nhận dù đáp án thực tế sai. |
| 7 · Chọn phương pháp | Dùng RLVR cho bài tính tồn kho khi có đáp án chuẩn và verifier tự động. Dùng SFT để học quy trình lập biên bản từ mẫu do chuyên gia viết. Dùng DPO khi người đánh giá chọn được câu giải thích rõ hơn trong hai câu trả lời, và khó viết verifier cho chất lượng diễn đạt. |
| Khai báo AI | Dùng Codex để đọc tài liệu, triển khai mã CP1–CP5, thêm ca hồi quy và soạn báo cáo. Đối chiếu bằng kiểm tra checkpoint, tính lại dự đoán zero-std và FPR từ dữ liệu repo. |
