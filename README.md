# EV Range Prediction Using Linear Regression

Predicts the driving range (km) of an electric vehicle from its specifications, using a Linear Regression model.

Take our model for a spin [here](https://ev-range-prediction-yugg.streamlit.app) or if you want to run locally there are instructions below.

Enjoy reading the README and do take a look at the codes! ✌️

## 1. Problem Statement
One of the major concerns of electric vehicle users is **range anxiety**, the fear that the battery will run out before reaching the destination or a charging station. This project estimates an EV's range from its specifications, so users can make better travel and charging decisions.

## 2. Objectives
- Explore and analyse electric vehicle data.
- Clean the data and select features.
- Build a Linear Regression model that predicts range.
- Evaluate the model properly (baseline comparison, cross-validation, residual analysis).

## 3. Dataset
- **Source:** EV specification data from [ev-database.org](https://ev-database.org), obtained as `EV_cars.csv` from Kaggle.
- **Size:** 360 cars, 9 columns.
- **Missing values:** `Fast_charge` had 2 missing values, filled with the median. `Price.DE.` has 51 missing values but is not used.

**Features used (inputs):**

| Feature | Meaning | Unit |
|---|---|---|
| Battery | Battery capacity | kWh |
| Efficiency | Energy used per distance | Wh/km |
| Fast_charge | Fast charging speed | km/h |
| Top_speed | Maximum speed | km/h |
| Acceleration | Time to reach 100 km/h | seconds |

**Target (output):** `Range` in km.

## 4. Technologies Used
Python, Pandas, NumPy, Matplotlib, Scikit-learn, Joblib, Jupyter Notebook / Google Colab.

## 5. Machine Learning Algorithm
**Linear Regression** is a supervised learning algorithm that predicts a continuous value by finding a linear relationship between the input features and the target. Here it predicts an EV's range from the five features above.

## 6. Project Workflow
1. Load and inspect the data
2. Clean the data (fill missing `Fast_charge` with the median, rename columns)
3. Exploratory analysis (correlation matrix, Battery vs Range plot)
4. Select features and split the data (80% train, 20% test)
5. Train the Linear Regression model
6. Evaluate: R², MAE, RMSE, baseline comparison, 5-fold cross-validation, residual plot, actual vs predicted plot
7. Save the trained model for use in an app

## 7. Results

| Metric | Value |
|---|---|
| R² (test set) | 0.978 |
| MAE (test set) | 10.9 km |
| RMSE (test set) | 15.1 km |
| R² (5-fold cross-validation) | 0.977 ± 0.001 |
| MAE (5-fold cross-validation) | 11.6 km |
| Baseline MAE (always predicting the mean range) | 83.1 km |

The model's error is about 87% lower than the baseline, and the model is typically off by about 3% of the average range (~370 km).

### Plots
![Battery vs Range](images/battery_vs_range.png)
![Actual vs Predicted](images/actual_vs_predicted.png)
![Residual Plot](images/residual_plot.png)

## 8. Limitations
- The residual plot shows slight curvature at the short and long range extremes, because range depends roughly on Battery ÷ Efficiency, which a purely linear model cannot capture exactly.
- The dataset is small (360 cars), and some cars appear as several variants.
- `Efficiency` is closely tied to range, which is why the model scores so well. It would not be known in advance for a car that hasn't been measured.
- Predictions outside the range of the training data (for example, a very large battery) are unreliable.

## 9. Project Files
```
├── EV_Range_prediction.ipynb   # Full notebook: analysis, training, evaluation
├── EV_cars.csv                 # Dataset
├── app.py                      # Streamlit app for predicting range
├── model/                      # Saved model files (.pkl)
├── images/                     # Plots used in this README
├── requirements.txt            # Python dependencies
└── README.md
```
 
## 10. How to Run
```bash
git clone https://github.com/krutikajadala-bit/EV-Range-Prediction.git
cd EV-Range-Prediction
pip install -r requirements.txt
```
 
**Run the notebook:**
```bash
jupyter notebook EV_Range_prediction.ipynb
```
 
**Run the app:**
```bash
streamlit run app.py
```
Then open the link shown in the terminal (usually `http://localhost:8501`).
 
## 11. Interface
The trained model is wrapped in a simple web app built with [Streamlit](https://streamlit.io) (`app.py`). You enter a car's specifications and the app returns the predicted range in km.
 
**The app has three tabs:**
- **Predict:** one input box for each of the five features, limited to the range seen in the training data, and a button that shows the estimated range.
- **Model details:** the algorithm, test and cross-validation R² scores, the coefficient of each feature, and the allowed input ranges.
- **About:** a short project summary, limitations, and a link to this repository.
 
**How it connects to the notebook:** at the end of the notebook, the trained model and the feature information (names, minimum and maximum values) are saved with `joblib`:
 
```python
joblib.dump(model, 'ev_range_model.pkl')
joblib.dump({'features': features, 'min': df[features].min(), 'max': df[features].max()}, 'ev_range_info.pkl')
```
 
`app.py` loads these two files from the `model/` folder, builds the input boxes from the saved feature list, and passes the entered values to the model.


---
**Project Domain:** Electric Vehicles (EV) | **Algorithm:** Linear Regression

**Team:** [Krutika Jadala](https://github.com/krutikajadala-bit), [Yug Mistry](https://github.com/yugmistry09), [Chinmay Patel](https://github.com/shivpatel16407), [Yashraj Rajpurohit](https://github.com/YRF1501)
