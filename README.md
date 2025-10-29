# Road Risk Prediction - Kaggle Competition 🚗📊

A comprehensive machine learning solution for predicting road accident risk using XGBoost with advanced feature engineering and Bayesian optimization.

## 🏆 Competition Overview

**Competition**: [Playground Series S5E10 - Predicting Road Accident Risk](https://www.kaggle.com/competitions/playground-series-s5e10)

**Objective**: Predict accident risk values for road segments based on various road characteristics, weather conditions, and temporal factors.

**Metric**: Root Mean Square Error (RMSE)

## 📁 Project Structure

```
Kaggle_Road_Risk/
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── .gitignore                  # Git ignore rules
├── data/                       # Raw competition data
│   ├── train.csv              # Training dataset (517,754 samples)
│   ├── test.csv               # Test dataset (172,586 samples)
│   ├── sample_submission.csv  # Sample submission format
│   └── playground-series-s5e10.zip # Original competition data
├── notebooks/                 # Jupyter notebooks
│   └── road_risk_clean.ipynb  # ✅ Final optimized implementation
├── submissions/               # Kaggle submission files
│   └── optimized_submission.csv # 🏆 Best submission (Optuna optimized)
├── models/                    # Model configurations and artifacts
│   └── model_config.json     # Best model hyperparameters
└── .venv/                     # Python virtual environment
```

## 🚀 Key Features

### 🎯 Model Optimization
- **Algorithm**: XGBoost Regressor with advanced regularization
- **Hyperparameter Optimization**: Optuna (Bayesian optimization with TPE sampler)
- **Multi-Seed Testing**: 5 random seeds tested to ensure stability
- **Cross-Validation**: 5-fold CV for robust performance estimation
- **500+ Trials**: 100 trials × 5 seeds for comprehensive optimization


## 📊 Results Summary

### Model Performance
| Metric | Value |
|--------|-------|
| **Cross-Validation RMSE** | Optimized via Optuna |
| **Training R²** | High performance |
| **Features Used** | 40+ engineered features |
| **Optimization Trials** | 500+ total trials |



## 📝 Usage Notes

### Running the Analysis
1. **Data Preparation**: Place competition data in `data/` folder
2. **Environment Setup**: Virtual environment with required packages
3. **Notebook Execution**: Run `road_risk_clean.ipynb` cell by cell
4. **Model Training**: Optuna optimization takes ~30-60 minutes
5. **Submission**: Generated `optimized_submission.csv` ready for upload

### Customization Options
- **Hyperparameter Ranges**: Modify search spaces in `objective()` function
- **Random Seeds**: Add/remove seeds in `RANDOM_SEEDS` list
- **Cross-Validation**: Adjust `CV_FOLDS` for different validation strategies
- **Trials**: Modify `OPTUNA_TRIALS` for optimization intensity

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional feature engineering ideas
- Alternative model architectures
- Ensemble method implementations
- Performance optimization techniques

---

**Last Updated**: October 29, 2025  
**Competition**: Kaggle Playground Series S5E10  
**Status**: Production Ready ✅