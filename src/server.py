from mcp.server.fastmcp import FastMCP, Image
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import io
import os
import sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# 1. Initialise the Server
mcp = FastMCP("Telco Data Analyst")

# 2. Load Data
csv_path = r"SPECIFY_YOUR_PATH_HERE\data\clean_data.csv"

try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    # We must NOT print to stdout. We write to stderr for debugging logs.
    sys.stderr.write(f"CRITICAL ERROR: Could not find csv at {csv_path}\n")
    # We create an empty df so the server doesn't crash immediately, 
    # but tools will fail gracefully.
    df = pd.DataFrame()

# 3. Global variables for ML model
churn_model = None
scaler = None
label_encoders = {}
feature_columns = None

def train_churn_model():
    """
    Trains a logistic regression model on the cleaned telco data.
    Called on server startup to prepare the model for predictions.
    """
    global churn_model, scaler, label_encoders, feature_columns
    
    if df.empty:
        sys.stderr.write("Cannot train model: dataset not loaded.\n")
        return None
    
    feature_columns = [col for col in df.columns if col != 'Churn']
    X = df[feature_columns].copy()
    y = df['Churn']
    
    # Encode categorical columns
    categorical_cols = X.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
    
    # Scale numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    # Train logistic regression
    churn_model = LogisticRegression(max_iter=1000, random_state=42)
    churn_model.fit(X_train, y_train)
    
    train_acc = churn_model.score(X_train, y_train)
    test_acc = churn_model.score(X_test, y_test)
    
    sys.stderr.write(f"Churn model trained. Train acc: {train_acc:.2%}, Test acc: {test_acc:.2%}\n")
    return churn_model

# Train model on startup
train_churn_model()

# 4. Define Tools

@mcp.tool()
def get_dataset_info() -> str:
    """
    Returns the column names, data types, and non-null counts.
    """
    if df.empty:
        return "Error: Dataset not loaded. Please check clean_data.csv exists."
    
    buffer = io.StringIO()
    df.info(buf=buffer)
    return buffer.getvalue()

@mcp.tool()
def get_summary_stats(column: str) -> str:
    """
    Calculates mean, median, min, max, and std dev for a numeric column.
    """
    if df.empty: return "Error: Dataset not loaded."
    if column not in df.columns:
        return f"Error: Column '{column}' not found."
    
    if not pd.api.types.is_numeric_dtype(df[column]):
        return f"Error: Column '{column}' is not numeric. Try plotting it instead."
    
    stats = df[column].describe()
    return stats.to_string()

@mcp.tool()
def plot_distribution(column: str) -> Image:
    """
    Generates a plot for a column and returns the image directly to the AI.
    For categorical columns, creates a horizontal bar chart.
    For numeric columns, creates a histogram with KDE.
    """
    if df.empty: return "Error: Dataset not loaded."
    if column not in df.columns:
        return "Error: Column not found"
    
    plt.figure(figsize=(10, 6))
    
    # Plotting Logic
    if df[column].dtype == 'object':
        sns.countplot(y=df[column], order=df[column].value_counts().index)
        plt.title(f"Distribution of {column}")
    else:
        sns.histplot(df[column], kde=True)
        plt.title(f"Distribution of {column}")
    
    # 1. Save locally (So YOU have a copy)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    filename = f"{column}_plot.png"
    filepath = os.path.join(current_dir, filename)
    plt.savefig(filepath)
    
    # 2. Save to Memory Buffer (So AI can see it)
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png")
    buffer.seek(0) # Rewind the buffer to the beginning
    
    plt.close()
    
    # 3. Return the Image Resource
    return Image(data=buffer.getvalue(), format="png")

@mcp.tool()
def get_correlation_matrix() -> Image:
    """
    Calculates Pearson correlation between numerical columns and returns a heatmap.
    Useful for understanding which features are related to each other and to churn.
    """
    if df.empty:
        return "Error: Dataset not loaded."
    
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    
    # Calculate correlation matrix
    corr_matrix = numeric_df.corr()
    
    # Create heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                fmt='.2f', linewidths=0.5, square=True)
    plt.title('Correlation Matrix of Numerical Features')
    plt.tight_layout()
    
    # 1. Save locally (So YOU have a copy)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(current_dir, "correlation_matrix.png")
    plt.savefig(filepath)
    
    # 2. Save to Memory Buffer (So AI can see it)
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png")
    buffer.seek(0) # Rewind the buffer to the beginning
    
    plt.close()
    
    # 3. Return the Image Resource
    return Image(data=buffer.getvalue(), format="png")

@mcp.tool()
def run_pandas_query(query_string: str) -> str:
    """
    Allows dynamic filtering of the telco dataframe using pandas query syntax.
    
    Example queries:
    - "SeniorCitizen == 'Yes' and MonthlyCharges > 70"
    - "Contract == 'Month-to-month'"
    - "Churn == 1 and tenure < 12"
    
    Returns a summary and the first 10 matching rows.
    """
    if df.empty:
        return "Error: Dataset not loaded."
    
    try:
        filtered_df = df.query(query_string)
        
        total_rows = len(filtered_df)
        percentage = (total_rows / len(df)) * 100
        
        result = f"Query: {query_string}\n"
        result += f"Results: {total_rows} rows ({percentage:.2f}% of data)\n"
        result += "-" * 50 + "\n"
        
        if total_rows > 0:
            result += filtered_df.head(10).to_string()
        else:
            result += "No matching rows found."
        
        return result
    
    except Exception as e:
        return f"Error executing query: {e}\nTip: Use column names like 'SeniorCitizen', 'MonthlyCharges', 'Churn', etc."

@mcp.tool()
def predict_churn(
    gender: str,
    senior_citizen: str,
    partner: str,
    dependents: str,
    tenure: int,
    phone_service: str,
    multiple_lines: str,
    internet_service: str,
    online_security: str,
    online_backup: str,
    device_protection: str,
    tech_support: str,
    streaming_tv: str,
    streaming_movies: str,
    contract: str,
    paperless_billing: str,
    payment_method: str,
    monthly_charges: float,
    total_charges: float
) -> str:
    """
    Predicts the probability of a customer churning based on their attributes.
    
    Parameters:
    - gender: 'Male' or 'Female'
    - senior_citizen: 'Yes' or 'No'
    - partner: 'Yes' or 'No'
    - dependents: 'Yes' or 'No'
    - tenure: Number of months as customer (0-72)
    - phone_service: 'Yes' or 'No'
    - multiple_lines: 'Yes' or 'No'
    - internet_service: 'DSL', 'Fiber optic', or 'No'
    - online_security: 'Yes' or 'No'
    - online_backup: 'Yes' or 'No'
    - device_protection: 'Yes' or 'No'
    - tech_support: 'Yes' or 'No'
    - streaming_tv: 'Yes' or 'No'
    - streaming_movies: 'Yes' or 'No'
    - contract: 'Month-to-month', 'One year', or 'Two year'
    - paperless_billing: 'Yes' or 'No'
    - payment_method: 'Electronic check', 'Mailed check', 'Bank transfer (automatic)', or 'Credit card (automatic)'
    - monthly_charges: Monthly payment amount
    - total_charges: Total amount paid to date
    
    Returns churn probability, risk level, and recommendation.
    """
    global churn_model, scaler, label_encoders, feature_columns
    
    if churn_model is None:
        return "Error: Model not trained. Server may have failed to initialise properly."
    
    # Build input dataframe
    input_data = pd.DataFrame([{
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }])
    
    # Encode categorical columns using saved encoders
    for col, le in label_encoders.items():
        if col in input_data.columns:
            try:
                input_data[col] = le.transform(input_data[col])
            except ValueError:
                return f"Error: Invalid value for {col}: {input_data[col].values[0]}"
    
    # Ensure column order matches training
    input_data = input_data[feature_columns]
    
    # Scale features
    input_scaled = scaler.transform(input_data)
    
    # Predict probability
    proba = churn_model.predict_proba(input_scaled)[0][1]
    churn_percentage = proba * 100
    
    # Determine risk level and recommendation
    if churn_percentage < 30:
        risk_level = "Low"
        recommendation = "Customer appears stable. Continue standard engagement."
    elif churn_percentage < 60:
        risk_level = "Medium"
        recommendation = "Monitor this customer. Consider proactive outreach or loyalty offers."
    else:
        risk_level = "High"
        recommendation = "High churn risk! Recommend immediate intervention: discount offers, contract upgrade incentives, or personalised retention call."
    
    result = f"Churn Probability: {churn_percentage:.1f}%\n"
    result += f"Risk Level: {risk_level}\n"
    result += f"Recommendation: {recommendation}"
    
    return result

# 5. Run the Server
if __name__ == "__main__":
    mcp.run()