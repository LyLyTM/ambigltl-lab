# ambigltl-lab

Mô hình đồ chơi **chính xác tuyệt đối** (toàn bộ số là `fractions.Fraction`,
thư viện chuẩn thuần) của khoảng cách giữa mơ hồ và độ khó trong dịch ngôn
ngữ tự nhiên sang LTL: tự nhất quán (self-consistency) gắn cờ cái gì, run
phân biệt hiếm tới đâu, và vòng hỏi làm rõ bằng run cụ thể rẻ hơn hỏi công
thức bao nhiêu — lấy cảm hứng từ abstract của arXiv:2612.36541 —
*Ambiguity Is Not Difficulty: Benchmarking Ambiguous Natural-Language-to-LTL
Translation* (Lawrence Liu, Zhiyu Ni, nộp 22/12/2026).

> Chỉ đọc abstract. Repo này **không** tái lập benchmark hay số liệu của tác
> giả (9.150 bản dịch, gắn cờ 42,9% yêu cầu rõ-mà-khó so 48,1% mơ hồ-khó,
> bỏ sót 74,7% mơ hồ-dễ, 97 yêu cầu/294 cách đọc, nhận diện run phân biệt
> dưới 35%, fine-tune nâng nhận diện dưới 3% lên 88,3–89,3% đều là khẳng
> định của tác giả, chưa tái lập). Nó tự định nghĩa một thế giới LTL trên
> trace hữu hạn nhỏ mà mọi đại lượng đều tính exact, để soi cơ chế.

## Mô hình

- **Thế giới LTLf**: mệnh đề {a, b}, trace hữu hạn độ dài L, next mạnh
  (`X` sai ở vị trí cuối); hai công thức tương đương khi cùng phán quyết
  trên mọi trace. Census toàn bộ công thức cỡ ≤ 5 theo lớp tương đương.
- **Kênh dịch**: yêu cầu có các cách đọc với trọng số lấy mẫu — một cách
  đọc là rõ (rõ-mà-khó = lớp đúng `p` cộng khối lỗi), nhiều cách đọc là mơ
  hồ (mơ hồ-dễ nhưng mô hình im lặng chọn một cách đọc trội). Tự nhất quán
  gắn cờ khi `n` bản dịch mẫu không tương đương hết: `1 − Σ wᵢⁿ`.
- **Run phân biệt**: trace mà các cách đọc bất đồng; tỉ lệ của chúng trong
  census trace, xác suất nhận diện bằng run ngẫu nhiên.
- **Hỏi làm rõ**: hỏi người dùng chấp nhận/loại một run cụ thể chia tập
  cách đọc ứng viên; DP tối ưu số câu kỳ vọng theo tập con, so run ngẫu
  nhiên và hỏi danh tính công thức có nhiễu (biểu quyết đa số).

## Phát hiện chính (số exact, xem `benchmarks/bench.py`)

1. **Cờ tự nhất quán đo khối trội, không đo mơ hồ.** Rõ-mà-khó `p=3/5`
   gắn cờ **91,20%** ở `n=5`, trong khi mơ hồ 3 cách đọc lệch
   (4/5, 1/10, 1/10) chỉ **67,23%** — yêu cầu rõ bị gắn cờ nhiều hơn yêu
   cầu mơ hồ. Cùng khối trội 4/5 thì rõ (`p=4/5`: 67,20%) và mơ hồ lệch
   (67,23%) gắn cờ gần như trùng khớp: cờ chỉ thấy `Σ wᵢⁿ`. Lỗi dịch chia
   ra 1 hay 32 lớp sai gần như không đổi cờ (91,20% → 92,22%).
2. **Không ngưỡng nào tách được hai loại ở ngân sách mẫu thực tế.** Thống
   kê số đếm trội nhất: lỗi Bayes (prior bằng nhau) giữa rõ-mà-khó và mơ
   hồ lệch là **35,90%** ở `n=3`, 32,25% ở `n=5`, vẫn 16,12% ở `n=20`.
   Với prevalence mơ hồ 1/10, chỉ **7,57%** yêu cầu bị gắn cờ thật sự mơ
   hồ; prevalence 1/2 cũng chỉ 42,44% — cờ chủ yếu là máy đo độ khó.
3. **Run phân biệt có thể cực hiếm, và dài hơn thì hiếm hơn.** `a U b` so
   `a W b` bất đồng trên đúng **1/256** trace độ dài 4 (trace toàn-a),
   1/1024 ở độ dài 5: nhận diện bằng run ngẫu nhiên cần kỳ vọng 256 run,
   100 run mới đạt 32,39%. Ngược lại phạm vi `next` bất đồng 43,75% mọi độ
   dài. Độ hiếm là tính chất của cặp cách đọc, không phải của "mơ hồ".
4. **Một số cách đọc sụp thành một trên trace hữu hạn.** `a U b` và
   `(a U b) ∧ F b` tương đương trên mọi trace hữu hạn; `G F a` và `F G a`
   cùng sụp về "a ở vị trí cuối". Census: 2.134 công thức cỡ ≤ 5 chỉ còn
   **368 lớp** tương đương (lớp lớn nhất 182 công thức). Với các cặp đã
   sụp, không run hữu hạn nào hỏi làm rõ được — mơ hồ đó chỉ tồn tại trên
   trace vô hạn.
5. **Liệt kê đủ cách đọc bằng lấy mẫu là bài toán coupon lệch.** Mơ hồ đều
   3 cách đọc: `n=10` liệt kê đủ 94,80%. Lệch (4/5, 1/10, 1/10): 41,00%;
   lệch (9/10, 1/20, 1/20): 15,12%, `n=40` vẫn chỉ 75,78%. Im lặng chọn
   cách trội càng mạnh, lấy mẫu càng không thấy các cách đọc còn lại.
6. **Hỏi run có mục tiêu rẻ hơn run ngẫu nhiên hàng chục–trăm lần.** DP tối
   ưu: until/weak-until đúng **1 câu** (hỏi đúng trace toàn-a) so kỳ vọng
   **256 câu** ngẫu nhiên; thứ tự eventually-both 5/3 câu so 17,57; phạm
   vi next 5/3 so 4,83. Giá trị nằm ở việc *tìm* run phân biệt, không ở
   việc hỏi nhiều.
7. **Hỏi công thức trả nhiễu người dùng.** Hỏi "có phải công thức này
   không" với tỉ lệ người dùng trả lời sai `e=1/4`: biểu quyết 9 lần còn
   sai 4,89%, 15 lần còn 1,73%; `e=2/5` thì 15 lần vẫn sai 21,31%. Run cụ
   thể người dùng phán quyết trực tiếp nên không mang lớp nhiễu này.
8. **Chọn im lặng trần đúng bằng 1/k khi ý định đều.** Ý định phân bố đều
   trên 3 cách đọc: lấy mẫu một bản dịch hay luôn chọn cách trội đều trúng
   đúng **33,33%** — độ lệch lấy mẫu không mua gì. Ý định lệch theo trọng
   số lấy mẫu: chọn trội 80,00% thắng lấy mẫu 66,00%. Viết lại không mơ hồ
   xoá mơ hồ nhưng giữ nguyên độ khó dịch `p`: hai trục tách hẳn nhau.

## Chạy

```sh
python3 -m unittest discover -s tests   # 27 test
python3 -m benchmarks.bench             # 8 bảng exact
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact (all-`Fraction`, stdlib-only) toy model inspired by the abstract of
arXiv:2612.36541 (ambiguity vs difficulty in NL-to-LTL translation).
Findings: the self-consistency flag measures dominant sampling mass, not
ambiguity — a clear-but-hard requirement (p=3/5) flags 91.20% at n=5 while
a skewed three-reading ambiguous one flags 67.23%, and equal dominant mass
makes clear and ambiguous flag rates coincide; no threshold separates the
two (Bayes error 32.25% at n=5, still 16.12% at n=20; at 1/10 prevalence
only 7.57% of flags are truly ambiguous); discriminating runs can be
extremely rare (until vs weak-until split on 1/256 length-4 traces, rarer
as traces lengthen) while other reading pairs split on 43.75%; some
readings collapse entirely on finite traces (2,134 formulas of size ≤5 form
only 368 equivalence classes), making clarification impossible there;
listing all readings by sampling is a skewed coupon problem (41.00% at
n=10 under 4/5,1/10,1/10 vs 94.80% uniform); targeted run queries cost 1
question where random runs cost 256 in expectation, and formula-identity
questions carry user noise that majority voting only slowly removes; and a
silent pick hits a uniformly-intended reading exactly 1/k of the time
regardless of sampling skew. The authors' benchmark and numbers are not
reproduced.
