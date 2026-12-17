# FORCE 2020 Lithofacies Prediction

DNN FE3 Extended Multiscale Ensemble.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The application performs live DNN inference using 70 preprocessed FE3 features.

Raw well-log preprocessing is not implemented.

This is the FE3 fallback ensemble, not the complete 22-network V4 pipeline.

Validation accuracy: 76.8991%

Test accuracy: 75.1197%
