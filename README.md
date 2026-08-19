# Information Gain Calculation Examples / مثال‌های محاسبه افزایش اطلاعات

This project provides Python scripts to demonstrate calculating Information Gain using `mutual_info_classif` from `scikit-learn`.

این پروژه شامل اسکریپت‌های پایتون برای نشان دادن نحوه محاسبه افزایش اطلاعات با استفاده از `mutual_info_classif` از کتابخانه `scikit-learn` است.

## Setup / نصب

To run these scripts, you will need `numpy` and `scikit-learn` installed.
برای اجرای این اسکریپت‌ها، نیاز به نصب `numpy` و `scikit-learn` دارید.

```bash
pip install numpy scikit-learn
```

## Running the code / اجرای کد

Run each script via Python:
هر اسکریپت را از طریق پایتون اجرا کنید:

```bash
python "Information Gain.py"
python "Information Gain 2.py"
```

## Description / توضیحات

### `Information Gain.py`
This script demonstrates the basic usage. The initial strings are properly encoded to numbers via `LabelEncoder` before calculation.
این اسکریپت کاربرد اولیه را نشان می‌دهد. رشته‌های اولیه قبل از محاسبه با استفاده از `LabelEncoder` به درستی به اعداد تبدیل می‌شوند.

### `Information Gain 2.py`
This script uses array manipulations to convert the data. It casts string arrays to integers effectively using `numpy.astype(int)`.
این اسکریپت از دستکاری‌های آرایه برای تبدیل داده‌ها استفاده می‌کند. این اسکریپت آرایه‌های رشته‌ای را با استفاده از `numpy.astype(int)` به صورت موثر به اعداد صحیح تبدیل می‌کند.
