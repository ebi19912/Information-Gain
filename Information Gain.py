import numpy as np
from sklearn.feature_selection import mutual_info_classif

# فرض کنید داده‌های ما شامل ویژگی‌ها (X) و برچسب‌ها (y) باشند.
# اینجا X را به صورت مثال تعریف می‌کنیم.

X = np.array([
    [30, 'مرد', 'کارمند'],
    [25, 'زن', 'دانشجو'],
    [35, 'زن', 'مهندس'],
    [22, 'مرد', 'دانشجو'],
    [28, 'مرد', 'کارمند'],
])

y = np.array(['باز', 'باز', 'باز', 'بسته', 'باز'])

# محاسبه افزایش اطلاعات برای هر ویژگی
info_gain = mutual_info_classif(X, y)

# چاپ افزایش اطلاعات برای هر ویژگی
for i, feature in enumerate(info_gain):
    print(f'افزایش اطلاعات برای ویژگی {i}: {feature}')
