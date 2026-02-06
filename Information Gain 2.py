import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# داده‌های ورودی
X = np.array([
    [30, 'مرد', 'کارمند'],
    [25, 'زن', 'دانشجو'],
    [35, 'زن', 'مهندس'],
    [22, 'مرد', 'دانشجو'],
    [28, 'مرد', 'کارمند'],
])

y = np.array(['باز', 'باز', 'باز', 'بسته', 'باز'])

# تبدیل متغیرهای دسته‌ای به متغیرهای عددی
label_encoder = LabelEncoder()
X[:, 1] = label_encoder.fit_transform(X[:, 1])  # تبدیل جنسیت به متغیر عددی
X[:, 2] = label_encoder.fit_transform(X[:, 2])  # تبدیل شغل به متغیر عددی

# حالا X دارای مقادیر عددی برای ویژگی‌های جنسیت و شغل است
print('\nX is: ',X)
# تبدیل هر عضو از آرایه X به عدد
X2 = []
for row in X:
    X2.append(list(map(int, row)))
print('\nX2 is : ',X2)
# محاسبه افزایش اطلاعات
from sklearn.feature_selection import mutual_info_classif
info_gain = mutual_info_classif(X2, y)
print('\nInformation Gain is: ',info_gain)
