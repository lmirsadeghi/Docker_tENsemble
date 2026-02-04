# Base image
FROM python:3.10-slim

# تنظیم مسیر کاری داخل کانتینر
WORKDIR /app

# کپی کل پروژه به داخل کانتینر
COPY . /app

# آپدیت pip
RUN pip install --upgrade pip

# نصب کتابخانه‌های پایتون موردنیاز پروژه
RUN pip install \
    numpy \
    pandas \
    scikit-learn \
    imbalanced-learn \
    xgboost \
    catboost

# دستور پیش‌فرض برای اجرای پایپ‌لاین
CMD ["python", "tENsemble.py"]
