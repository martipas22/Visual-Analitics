"""Download the data (if needed), build the dataset, train the models and compute SHAP.

    python run_all.py
"""
import subprocess
import sys

for script in ["src/download_data.py", "src/build_dataset.py", "src/train.py", "src/explain.py"]:
    print(f"\n=== python {script} ===")
    subprocess.run([sys.executable, script], check=True)
print("\nDone. Start the app with:  python -m streamlit run app/app.py")
