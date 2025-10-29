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
├── LICENSE                     # MIT License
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

### 🔧 Advanced Feature Engineering
- **Interaction Features**: `speed_limit × num_lanes`, `speed_limit × curvature`
- **Risk Categorization**: High-speed, high-curvature, many-accidents indicators
- **Time-based Features**: Rush hour detection, night time indicators
- **Weather-Lighting Combinations**: Dangerous conditions detection
- **Polynomial Features**: Squared terms for key numerical variables
- **Binned Features**: Speed categorization into Low/Medium/High/Very High
- **Road Risk Scores**: Domain-specific risk mappings by road type

### 🎯 Model Optimization
- **Algorithm**: XGBoost Regressor with advanced regularization
- **Hyperparameter Optimization**: Optuna (Bayesian optimization with TPE sampler)
- **Multi-Seed Testing**: 5 random seeds tested to ensure stability
- **Cross-Validation**: 5-fold CV for robust performance estimation
- **500+ Trials**: 100 trials × 5 seeds for comprehensive optimization

### 📈 Performance Tracking
- **Cross-Validation RMSE**: Reliable performance estimation
- **Feature Importance Analysis**: Top contributing features identification
- **Overfitting Detection**: Training vs. validation performance monitoring
- **Residual Analysis**: Model diagnostic visualizations

## 🛠️ Technical Implementation

### Dependencies
```python
pandas>=1.5.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=1.7.0
optuna>=3.4.0
matplotlib>=3.7.0
seaborn>=0.12.0
scipy>=1.11.0
```

### Installation & Setup
```bash
# Clone the repository
git clone <repository-url>
cd Kaggle_Road_Risk

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Model
```bash
# Navigate to notebooks directory
cd notebooks

# Run the optimized notebook
jupyter notebook road_risk_clean.ipynb
```

## 📊 Results Summary

### Model Performance
| Metric | Value |
|--------|-------|
| **Cross-Validation RMSE** | Optimized via Optuna |
| **Training R²** | High performance |
| **Features Used** | 40+ engineered features |
| **Optimization Trials** | 500+ total trials |

### Submission History
| Submission | Description | Method |
|------------|-------------|---------|
| `optimized_submission.csv` | **Final Best** | Optuna + Multi-seed optimization |

## 🔍 Methodology

### 1. Exploratory Data Analysis (EDA)
- Target variable distribution analysis
- Statistical property assessment (skewness, kurtosis)
- Categorical and numerical variable relationships
- Correlation analysis and visualization

### 2. Feature Engineering Strategy
- **Domain Knowledge**: Road safety and traffic patterns
- **Statistical Insights**: Quantile-based categorizations
- **Interaction Effects**: Multiplicative feature combinations
- **Temporal Patterns**: Time-of-day and seasonal effects

### 3. Model Development Pipeline
```python
# 1. Data Loading & EDA
train_df, test_df = load_data()
perform_eda(train_df)

# 2. Feature Engineering
X_train, y_train = engineer_features(train_df)

# 3. Hyperparameter Optimization
best_params = optuna_optimization(X_train, y_train, seeds=[42, 123, 456, 789, 999])

# 4. Final Model Training
final_model = XGBRegressor(**best_params)
final_model.fit(X_train, y_train)

# 5. Predictions & Submission
predictions = final_model.predict(X_test)
create_submission(predictions)
```

### 4. Validation Strategy
- **5-Fold Cross-Validation**: Robust performance estimation
- **Multiple Random Seeds**: Stability assessment across different initializations
- **Overfitting Detection**: Training vs. validation performance comparison
- **Residual Analysis**: Model assumption validation

## 📋 Key Learnings

### ✅ What Worked Well
- **Optuna Optimization**: Superior to grid/random search approaches
- **Feature Engineering**: Domain-specific features showed high importance
- **Multi-Seed Testing**: Identified best performing random seed configuration
- **Cross-Validation**: Reliable performance estimation methodology

### 🔄 Potential Improvements
- **Ensemble Methods**: Combine multiple models for better performance
- **Advanced Feature Selection**: Automated feature importance filtering
- **Deep Learning**: Neural network comparison studies
- **External Data**: Weather/traffic data integration possibilities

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

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Kaggle Community**: For the competition and datasets
- **XGBoost Team**: For the excellent gradient boosting framework
- **Optuna Team**: For the powerful hyperparameter optimization library
- **Open Source Community**: For the amazing machine learning ecosystem

---

**Last Updated**: October 29, 2025  
**Competition**: Kaggle Playground Series S5E10  
**Status**: Production Ready ✅