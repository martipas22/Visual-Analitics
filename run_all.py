"""Build the dataset, train the models and compute SHAP in one go.

    python run_all.py
    python run_all.py --with-prev-value
"""
import subprocess
import sys

extra = ["--with-prev-value"] if "--with-prev-value" in sys.argv else []
for step in (["src/build_dataset.py"], ["src/train.py", *extra], ["src/explain.py"]):
    print(f"\n=== python {' '.join(step)} ===")
    subprocess.run([sys.executable, *step], check=True)
print("\nDone. Start the app with:  python -m streamlit run app/app.py")
