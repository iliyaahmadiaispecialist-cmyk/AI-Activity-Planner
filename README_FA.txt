AI Activity Planner - راهنمای اجرا

۱) Python 3.10 یا جدیدتر را نصب کنید.
۲) ترمینال VS Code را در همین پوشه باز کنید.
۳) محیط مجازی بسازید و فعال کنید (اختیاری ولی پیشنهادشده):
   Windows:
     py -m venv .venv
     .venv\\Scripts\\activate
4) وابستگی‌ها را نصب کنید:
     pip install -r requirements.txt
۵) برنامه را اجرا کنید:
     streamlit run app.py

نکته درباره مدل:
فایل مدل ذخیره‌شده و metadata در فایل‌های اولیه ارسالی وجود نداشتند.
بنابراین برنامه در اولین اجرا، همان سه الگوریتم موجود در نوت‌بوک را با
۵-Fold Cross Validation مقایسه می‌کند (Logistic Regression، Random Forest،
Extra Trees)، بهترین مدل را انتخاب می‌کند و فایل‌های مدل و metadata را در
پوشه artifacts می‌سازد. اجراهای بعدی مدل ذخیره‌شده را بارگذاری می‌کنند.

فایل activity_planner_dataset.csv باید کنار app.py باشد.
