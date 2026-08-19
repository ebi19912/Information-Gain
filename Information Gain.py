import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

# English: Suppose our data includes features (X) and labels (y).
# Persian: فرض کنید داده‌های ما شامل ویژگی‌ها (X) و برچسب‌ها (y) باشند.
# English: Here we define X as an example.
# Persian: اینجا X را به صورت مثال تعریف می‌کنیم.

X = np.array([
    [30, 'مرد', 'کارمند'],
    [25, 'زن', 'دانشجو'],
    [35, 'زن', 'مهندس'],
    [22, 'مرد', 'دانشجو'],
    [28, 'مرد', 'کارمند'],
])

y = np.array(['باز', 'باز', 'باز', 'بسته', 'باز'])

# ----------------- FAULTY CODE COMMENTED OUT -----------------
# English: The following line is commented out because calculating mutual information
# directly on strings causes a ValueError.
# Persian: خط زیر کامنت شده است زیرا محاسبه افزایش اطلاعات مستقیما بر روی رشته‌ها
# باعث ایجاد خطای ValueError می‌شود.
#
# info_gain = mutual_info_classif(X, y)
# -------------------------------------------------------------

# English: Convert categorical variables (Gender and Job) to numerical variables
# Persian: تبدیل متغیرهای دسته‌ای (جنسیت و شغل) به متغیرهای عددی
label_encoder = LabelEncoder()
X[:, 1] = label_encoder.fit_transform(X[:, 1])  # English: Transform Gender / Persian: تبدیل جنسیت
X[:, 2] = label_encoder.fit_transform(X[:, 2])  # English: Transform Job / Persian: تبدیل شغل

# English: We also need to cast the whole array to integers because mutual_info_classif expects numerical datatypes.
# Persian: ما همچنین باید کل آرایه را به عدد صحیح تبدیل کنیم زیرا mutual_info_classif انتظار داده‌های عددی دارد.
X = X.astype(int)

# English: Calculate Information Gain for each feature
# Persian: محاسبه افزایش اطلاعات برای هر ویژگی
info_gain = mutual_info_classif(X, y)

# English: Print Information Gain for each feature
# Persian: چاپ افزایش اطلاعات برای هر ویژگی
for i, feature in enumerate(info_gain):
    print(f'افزایش اطلاعات برای ویژگی {i}: {feature}')
    # print(f'Information gain for feature {i}: {feature}')
