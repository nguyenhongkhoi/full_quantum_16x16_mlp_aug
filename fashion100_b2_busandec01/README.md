# Fashion-MNIST 100 epoch

S1 hoàn tất 100 epoch. MAX và CK đều là 90,13% validation tại epoch 68 [s1/summary.json]. Sáu run CNN 100 epoch trên 5060 Ti đã hoàn tất [cnn/*/summary.json].

B2 được chuyển từ 5060 Ti sang Busan sau epoch 46. MAX và CK ghi được đều là 89,47% tại epoch 45 [b2_from_5060/history.csv]. Resume trên Busan thoát với mã -1073740791 trước khi ghi epoch 47 [logs/fashion100_b2resume.txt]. Thư mục b2_resume chứa cấu hình và log của lần resume.
