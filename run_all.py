"""Run the whole pipeline: build dataset -> train -> explain.

    python run_all.py                    # model without last season's value
    python run_all.py --with-prev-value  # model that also uses it
"""
import subprocess
import sys

extra = ["--with-prev-value"] if "--with-prev-value" in sys.argv else []
for step in (["src/build_dataset.py"], ["src/train.py", *extra], ["src/explain.py"]):
    print(f"\n=== python {' '.join(step)} ===")
    subprocess.run([sys.executable, *step], check=True)
print("\nDone. Start the app with:  streamlit run app/app.py")
