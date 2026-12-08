# HD-EMG Cerebral Palsy Dashboard

This is a Streamlit dashboard showing the results of the HD-EMG (biceps/triceps) + elbow torque study of 33 children: 10 with cerebral palsy (CP) and 23 typically developing (TD).

- **Entry point:** `dashboard/app.py`
- **Run locally:**
  1. `pip install -r requirements.txt`
  2. `streamlit run dashboard/app.py`

All figures and tables are read from `results/` and `data/`, produced by the offline analysis pipeline.

This is a research prototype and not a clinical tool.
