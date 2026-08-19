import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_classif

# English: Input data
# Persian: داده‌های ورودی
X = np.array([
    [30, 'مرد', 'کارمند'],
    [25, 'زن', 'دانشجو'],
    [35, 'زن', 'مهندس'],
    [22, 'مرد', 'دانشجو'],
    [28, 'مرد', 'کارمند'],
])

y = np.array(['باز', 'باز', 'باز', 'بسته', 'باز'])

# English: Convert categorical variables to numerical variables
# Persian: تبدیل متغیرهای دسته‌ای به متغیرهای عددی
label_encoder = LabelEncoder()
X[:, 1] = label_encoder.fit_transform(X[:, 1])  # English: Transform gender / Persian: تبدیل جنسیت به متغیر عددی
X[:, 2] = label_encoder.fit_transform(X[:, 2])  # English: Transform job / Persian: تبدیل شغل به متغیر عددی

# English: Now X has numerical values for gender and job features
# Persian: حالا X دارای مقادیر عددی برای ویژگی‌های جنسیت و شغل است
print('\nX is: ', X)

# ----------------- FAULTY CODE COMMENTED OUT -----------------
# English: This code is commented out because it's an inefficient way to convert
# types in numpy arrays.
# Persian: این کد کامنت شده است زیرا راهی ناکارآمد برای تبدیل انواع داده
# در آرایه‌های numpy است.
#
# تبدیل هر عضو از آرایه X به عدد
# X2 = []
# for row in X:
#     X2.append(list(map(int, row)))
# print('\nX2 is : ',X2)
# -------------------------------------------------------------

# English: We cast the numpy array to integer efficiently instead.
# Persian: در عوض ما آرایه numpy را به صورت بهینه به اعداد صحیح تبدیل می‌کنیم.
X2 = X.astype(int)
print('\nX2 is : \n', X2)

# English: Calculate Information Gain
# Persian: محاسبه افزایش اطلاعات
info_gain = mutual_info_classif(X2, y)
print('\nInformation Gain is: ', info_gain)
