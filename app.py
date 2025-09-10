from flask import Flask, request, jsonify, session, send_file
from flask_cors import CORS
from sqlalchemy import create_engine
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import json
import traceback
import threading
import time
import mysql.connector
from mysql.connector import Error
import os
from functools import wraps
from dotenv import load_dotenv
from datetime import datetime, timedelta
import csv
from io import StringIO

# Add these imports at the top of your app.py
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import base64
from io import BytesIO


# Load environment variables
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'fallback-secret-key')
CORS(app, supports_credentials=True, origins=["http://localhost:5000", "http://127.0.0.1:5000"])

# Database configuration from environment variables
DB_CONFIG = {
    'user': os.getenv('DB_USER', 'root'),
    'password': os.getenv('DB_PASSWORD', ''),
    'host': os.getenv('DB_HOST', 'localhost'),
    'database': os.getenv('DB_NAME', 'test_db')
}

# API Keys from environment variables
API_KEYS = {
    'dashboard': os.getenv('DASHBOARD_API_KEY', 'dashboard_ey5PHxRQ5gSL8zVyFhLqlMtrPcm4k5Zx'),
    'prediction': os.getenv('PREDICTION_API_KEY', 'prediction_E96VH9sTOPXsiJZU8BuJE2j7Xtz3n6Ub'),
    'data': os.getenv('DATA_API_KEY', 'data_i0v4IktNP9ZxavOpr3NGIVi7g4nlWr5S'),
    'model': os.getenv('MODEL_API_KEY', 'model_8MxfNfNWg1slwEmfBnqPYcMei6Y90dtd'),
    'auth': os.getenv('AUTH_API_KEY', 'auth_ygLtGnv1aBDgINux3dmxRHD7U7ASwLTn')
}

# Global variables for training status
training_status = {
    'is_training': False,
    'progress': 0,
    'message': 'Not started',
    'results': None,
    'error': None
}

# API Key middleware
def require_api_key(api_type):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            # For development, bypass API key checking
            if os.getenv('FLASK_ENV') == 'development':
                return f(*args, **kwargs)
            
            # Production: Check API key
            api_key = request.headers.get('X-API-Key') or request.args.get('api_key')
            expected_key = API_KEYS.get(api_type)
            
            if api_key and api_key == expected_key:
                return f(*args, **kwargs)
            
            return jsonify({'error': 'Invalid API key', 'service': api_type}), 401
        return decorated_function
    return decorator

def get_db_connection():
    try:
        connection = mysql.connector.connect(**DB_CONFIG)
        return connection
    except Error as e:
        print(f"Error connecting to MySQL database: {e}")
        return None

# Initialize database with sample data if empty
def initialize_database():
    connection = get_db_connection()
    if not connection:
        return False
    
    try:
        cursor = connection.cursor()
        
        # Check if students table exists
        cursor.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = %s AND table_name = 'students'", (DB_CONFIG['database'],))
        table_exists = cursor.fetchone()[0] > 0
        
        if not table_exists:
            # Create students table
            cursor.execute("""
                CREATE TABLE students (
                    student_id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(100),
                    age INT,
                    gender VARCHAR(10),
                    academic_performance INT,
                    stress_level INT,
                    sleep_quality INT,
                    anxiety_level INT,
                    exercise_hours FLOAT,
                    study_hours FLOAT,
                    social_activity INT,
                    financial_stress INT,
                    part_time_job VARCHAR(3),
                    screen_time FLOAT,
                    diet_quality INT,
                    smoking INT,
                    alcohol FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            print("Created students table")
        
        cursor.execute("SELECT COUNT(*) FROM students")
        count = cursor.fetchone()[0]
        
        if count == 0:
            # Insert sample data
            sample_data = [
                ('John Doe', 20, 'Male', 85, 2, 7, 3, 5.0, 4.0, 4, 3, 'No', 6.0, 7, 0, 1.0),
                ('Jane Smith', 21, 'Female', 92, 1, 8, 2, 6.0, 3.5, 5, 2, 'Yes', 5.5, 8, 0, 0.5),
                ('Mike Johnson', 22, 'Male', 78, 3, 6, 5, 3.0, 5.0, 3, 5, 'No', 7.0, 6, 2, 2.0),
                ('Sarah Wilson', 19, 'Female', 88, 2, 7, 4, 4.5, 4.5, 4, 4, 'Yes', 6.5, 7, 0, 1.5),
                ('David Brown', 20, 'Male', 75, 4, 5, 6, 2.0, 6.0, 2, 6, 'No', 8.0, 5, 5, 3.0),
                ('Emily Davis', 21, 'Female', 95, 1, 9, 1, 7.0, 3.0, 6, 1, 'No', 4.0, 9, 0, 0.0)
            ]
            
            cursor.executemany("""
                INSERT INTO students (name, age, gender, academic_performance, stress_level, 
                sleep_quality, anxiety_level, exercise_hours, study_hours, social_activity, 
                financial_stress, part_time_job, screen_time, diet_quality, smoking, alcohol)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, sample_data)
            
            connection.commit()
            print(f"Inserted {len(sample_data)} sample records")
        
        return True
        
    except Error as e:
        print(f"Error initializing database: {e}")
        return False
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

# Initialize database on startup
initialize_database()

@app.route('/')
def serve_index():
    try:
        with open('index.html', 'r', encoding='utf-8') as file:
            return file.read()
    except FileNotFoundError:
        return "Error: index.html file not found", 500

# --------------------------
# AUTHENTICATION API
# --------------------------
@app.route('/api/auth/login', methods=['POST'])
@require_api_key('auth')
def api_login():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    
    if not username or not password:
        return jsonify({'error': 'Username and password required'}), 400
    
    if username == 'admin' and password == 'admin123':
        session['user'] = {'username': 'admin', 'is_admin': True}
        return jsonify({
            'message': 'Login successful', 
            'user': {'username': 'admin', 'is_admin': True}
        })
    else:
        return jsonify({'error': 'Invalid credentials'}), 401

@app.route('/api/auth/logout', methods=['POST'])
@require_api_key('auth')
def api_logout():
    session.pop('user', None)
    return jsonify({'message': 'Logout successful'})

@app.route('/api/auth/check', methods=['GET'])
@require_api_key('auth')
def api_check_auth():
    if 'user' in session:
        return jsonify({'authenticated': True, 'user': session['user']})
    return jsonify({'authenticated': False}), 401

# --------------------------
# DASHBOARD API
# --------------------------
@app.route('/api/dashboard/metrics', methods=['GET'])
@require_api_key('dashboard')
def api_dashboard_metrics():
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor(dictionary=True)
        
        # Total students
        cursor.execute("SELECT COUNT(*) as total FROM students")
        total_students = cursor.fetchone()['total']
        
        # Average stress level
        cursor.execute("SELECT AVG(stress_level) as avg_stress FROM students WHERE stress_level IS NOT NULL")
        avg_stress = cursor.fetchone()['avg_stress'] or 0
        
        # High stress students (stress_level >= 7)
        cursor.execute("SELECT COUNT(*) as high_stress FROM students WHERE stress_level >= 7")
        high_stress = cursor.fetchone()['high_stress']
        
        # Recent interventions (high stress in last 7 days)
        cursor.execute("""
            SELECT COUNT(*) as interventions 
            FROM students 
            WHERE stress_level >= 7 AND created_at >= DATE_SUB(NOW(), INTERVAL 7 DAY)
        """)
        interventions = cursor.fetchone()['interventions']
        
        # Model status
        model_loaded = os.path.exists('stress_level_pipeline.pkl')
        
        return jsonify({
            'total_students': total_students,
            'avg_stress': round(float(avg_stress), 1),
            'high_stress_count': high_stress,
            'intervention_count': interventions,
            'model_status': 'Trained' if model_loaded else 'Not Trained'
        })
    except Error as e:
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

@app.route('/api/dashboard/charts', methods=['GET'])
@require_api_key('dashboard')
def api_dashboard_charts():
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor(dictionary=True)
        
        # ... existing code ...
        
        # Convert all values to Python native types
        chart_data = {
            'stress_distribution': {
                'labels': levels,
                'values': [int(counts.get(level, 0)) for level in levels]  # Convert to int
            },
            'stress_trend': {
                'labels': trend_labels,
                'values': [float(value) for value in trend_values]  # Convert to float
            },
            'performance_stress': {
                'labels': performance_labels,
                'values': [float(value) for value in performance_values]  # Convert to float
            }
        }
        
        return jsonify(chart_data)
    except Error as e:
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()
# --------------------------
# PREDICTION API
# --------------------------
@app.route('/api/predict/calculate', methods=['POST'])
@require_api_key('prediction')
def api_predict_calculate():
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'error': 'No prediction data provided',
                'status': 400
            }), 400
        
        # Check if model exists
        model_path = 'stress_level_pipeline.pkl'
        binning_path = 'binning_info.pkl'
        
        if not os.path.exists(model_path) or not os.path.exists(binning_path):
            return jsonify({
                'error': 'Model not trained yet. Please train the model first.',
                'status': 400,
                'requires_training': True
            }), 400
        
        # Load model and binning info
        try:
            pipeline = joblib.load(model_path)
            binning_info = joblib.load(binning_path)
        except Exception as e:
            return jsonify({
                'error': f'Failed to load model: {str(e)}',
                'status': 500
            }), 500
        
        # Map frontend field names to database field names
        field_mapping = {
            'academic-performance': 'academic_performance',
            'sleep-hours': 'sleep_quality',
            'social-support': 'social_activity',
            'extracurricular': 'exercise_hours',
            'financial-pressure': 'financial_stress',
            'study-hours': 'study_hours'
        }
        
        # Prepare input data with defaults
        input_data = {
            'academic_performance': int(data.get('academicPerformance', 75)),
            'sleep_quality': float(data.get('sleepHours', 7.0)),
            'social_activity': 3 if data.get('socialSupport') == 'low' else 
                             4 if data.get('socialSupport') == 'medium' else 5,
            'exercise_hours': float(data.get('extracurricular', 3.0)),
            'financial_stress': 3 if data.get('financialPressure') == 'low' else 
                             4 if data.get('financialPressure') == 'medium' else 5,
            'study_hours': float(data.get('studyHours', 4.0)),
            'age': 20,
            'gender': 'Unknown',
            'anxiety_level': 4,
            'part_time_job': 'No',
            'screen_time': 6.0,
            'diet_quality': 7,
            'smoking': 0,
            'alcohol': 0.5
        }
        
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Make prediction
        try:
            prediction = int(pipeline.predict(input_df)[0])
            probabilities = [float(prob) for prob in pipeline.predict_proba(input_df)[0]]
        except Exception as e:
            return jsonify({
                'error': f'Prediction failed: {str(e)}',
                'status': 500
            }), 500
        
        # Map prediction to labels
        stress_labels = {0: 'Low', 1: 'Medium', 2: 'High'}
        stress_label = stress_labels.get(prediction, 'Unknown')
        
        # Calculate stress range
        bin_ranges = {
            0: f"{binning_info['bins'][0]}-{binning_info['bins'][1]}",
            1: f"{binning_info['bins'][1]+1}-{binning_info['bins'][2]}",
            2: f"{binning_info['bins'][2]+1}-{binning_info['bins'][3]}"
        }
        
        result = {
            'prediction': prediction,
            'stress_level': stress_label,
            'stress_range': bin_ranges.get(prediction, 'Unknown'),
            'probabilities': probabilities,
            'wellness_score': max(0, min(100, 100 - (prediction * 33))),
            'status': 200
        }
        
        return jsonify(result)
        
    except Exception as e:
        app.logger.error(f"Unexpected error in prediction: {str(e)}")
        return jsonify({
            'error': f'Unexpected error: {str(e)}',
            'status': 500
        }), 500

@app.route('/api/predict/save', methods=['POST'])
@require_api_key('prediction')
def api_predict_save():
    data = request.get_json()
    
    if not data:
        return jsonify({'error': 'No prediction data to save'}), 400
    
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor()
        cursor.execute("""
            INSERT INTO students 
            (name, age, gender, academic_performance, stress_level, sleep_quality, 
             anxiety_level, exercise_hours, study_hours, social_activity, 
             financial_stress, part_time_job, screen_time, diet_quality, smoking, alcohol)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            data.get('name', 'Anonymous Student'),
            data.get('age'),
            data.get('gender'),
            data.get('academic_performance'),
            data.get('stress_level'),
            data.get('sleep_quality'),
            data.get('anxiety_level'),
            data.get('exercise_hours'),
            data.get('study_hours'),
            data.get('social_activity'),
            data.get('financial_stress'),
            data.get('part_time_job'),
            data.get('screen_time'),
            data.get('diet_quality'),
            data.get('smoking'),
            data.get('alcohol')
        ))
        
        connection.commit()
        return jsonify({'message': 'Prediction saved successfully', 'student_id': cursor.lastrowid})
        
    except Error as e:
        connection.rollback()
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

# --------------------------
# DATA MANAGEMENT API
# --------------------------
@app.route('/api/data/students', methods=['GET'])
@require_api_key('data')
def api_get_students():
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor(dictionary=True)
        cursor.execute("""
            SELECT student_id, name, age, gender, academic_performance, stress_level, 
                   sleep_quality, anxiety_level, exercise_hours, study_hours, 
                   social_activity, financial_stress, part_time_job, screen_time, 
                   diet_quality, smoking, alcohol, created_at
            FROM students 
            ORDER BY student_id DESC 
            LIMIT 100
        """)
        
        data = cursor.fetchall()
        
        # Convert datetime objects to strings
        for item in data:
            if 'created_at' in item and item['created_at']:
                item['created_at'] = item['created_at'].isoformat()
        
        return jsonify(data)
    except Error as e:
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

@app.route('/api/data/students', methods=['POST'])
@require_api_key('data')
def api_add_student():
    data = request.get_json()
    
    if not data:
        return jsonify({'error': 'No student data provided'}), 400
    
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor()
        cursor.execute("""
            INSERT INTO students 
            (name, age, gender, academic_performance, stress_level, sleep_quality, 
             anxiety_level, exercise_hours, study_hours, social_activity, 
             financial_stress, part_time_job, screen_time, diet_quality, smoking, alcohol)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            data.get('name'),
            data.get('age'),
            data.get('gender'),
            data.get('academic_performance'),
            data.get('stress_level'),
            data.get('sleep_quality'),
            data.get('anxiety_level'),
            data.get('exercise_hours'),
            data.get('study_hours'),
            data.get('social_activity'),
            data.get('financial_stress'),
            data.get('part_time_job'),
            data.get('screen_time'),
            data.get('diet_quality'),
            data.get('smoking'),
            data.get('alcohol')
        ))
        
        connection.commit()
        return jsonify({'message': 'Student added successfully', 'student_id': cursor.lastrowid})
        
    except Error as e:
        connection.rollback()
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

@app.route('/api/data/students/<int:student_id>', methods=['DELETE'])
@require_api_key('data')
def api_delete_student(student_id):
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor()
        cursor.execute("DELETE FROM students WHERE student_id = %s", (student_id,))
        
        if cursor.rowcount == 0:
            return jsonify({'error': 'Student not found'}), 404
        
        connection.commit()
        return jsonify({'message': 'Student deleted successfully'})
        
    except Error as e:
        connection.rollback()
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

@app.route('/api/data/export', methods=['GET'])
@require_api_key('data')
def api_export_data():
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor(dictionary=True)
        cursor.execute("SELECT * FROM students")
        data = cursor.fetchall()
        
        # Create CSV in memory
        output = StringIO()
        writer = csv.DictWriter(output, fieldnames=data[0].keys() if data else [])
        writer.writeheader()
        writer.writerows(data)
        
        # Return CSV file
        output.seek(0)
        return send_file(
            output,
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'student_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        )
        
    except Error as e:
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

# --------------------------
# MODEL MANAGEMENT API
# --------------------------
def train_model():
    global training_status
    
    try:
        training_status['is_training'] = True
        training_status['progress'] = 10
        training_status['message'] = 'Connecting to database...'
        
        connection = get_db_connection()
        if not connection:
            training_status['error'] = 'Database connection failed'
            training_status['is_training'] = False
            return
        
        training_status['progress'] = 20
        training_status['message'] = 'Fetching data from database...'
        
        query = "SELECT * FROM students WHERE stress_level IS NOT NULL"
        df = pd.read_sql(query, connection)
        
        # Check if we have enough data
        if len(df) < 10:
            training_status['error'] = f'Not enough data for training. Need at least 10 records with stress_level, but only {len(df)} found.'
            training_status['is_training'] = False
            return
        
        training_status['progress'] = 25
        training_status['message'] = 'Analyzing class distribution...'
        
        # Check class distribution
        class_counts = df['stress_level'].value_counts()
        print(f"Class distribution: {dict(class_counts)}")
        
        # Bin stress levels into 3 categories to handle class imbalance
        training_status['progress'] = 30
        training_status['message'] = 'Binning stress levels into categories...'
        
        # Define bin edges and labels
        bins = [0, 3, 6, 10]  # Low: 0-3, Medium: 4-6, High: 7-10
        labels = [0, 1, 2]    # 0=Low, 1=Medium, 2=High
        
        # Apply binning
        df['stress_category'] = pd.cut(df['stress_level'], bins=bins, labels=labels, include_lowest=True)
        
        # Check new class distribution
        new_class_counts = df['stress_category'].value_counts()
        print(f"Class distribution after binning: {dict(new_class_counts)}")
        
        # Ensure we have at least 2 different classes with sufficient samples
        if len(new_class_counts) < 2:
            training_status['error'] = f'Need at least 2 different stress categories for training. Current distribution: {dict(new_class_counts)}'
            training_status['is_training'] = False
            return
            
        # Check if any class has too few samples
        min_class_size = new_class_counts.min()
        if min_class_size < 3:
            training_status['error'] = f'One or more classes have too few samples. Minimum class size should be 3. Current distribution: {dict(new_class_counts)}'
            training_status['is_training'] = False
            return
            
        training_status['progress'] = 40
        training_status['message'] = 'Preprocessing data...'
        
        # Drop unnecessary columns
        df = df.drop(['student_id', 'name', 'created_at', 'stress_level'], axis=1, errors='ignore')
        
        X = df.drop('stress_category', axis=1)
        y = df['stress_category']
        
        # Identify categorical and numerical columns
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # Create preprocessing pipelines
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_cols),
                ('cat', categorical_transformer, categorical_cols)
            ])
        
        # Train-test split with stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        training_status['progress'] = 60
        training_status['message'] = 'Training model...'
        
        # Use Random Forest classifier with class weighting
        model = RandomForestClassifier(
            n_estimators=100, 
            random_state=42,
            class_weight='balanced'  # Handle class imbalance
        )
        
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])
        
        # Use cross-validation to ensure model robustness
        training_status['progress'] = 70
        training_status['message'] = 'Performing cross-validation...'
        
        cv = StratifiedKFold(n_splits=min(5, min_class_size), shuffle=True, random_state=42)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='accuracy')
        
        training_status['progress'] = 80
        training_status['message'] = 'Finalizing model training...'
        
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Get detailed metrics
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        training_status['progress'] = 90
        training_status['message'] = 'Saving model...'
        
        # Save the pipeline
        joblib.dump(pipeline, 'stress_level_pipeline.pkl')
        
        # Save the binning information
        binning_info = {
            'bins': bins,
            'labels': labels,
            'original_distribution': dict(class_counts),
            'binned_distribution': dict(new_class_counts)
        }
        joblib.dump(binning_info, 'binning_info.pkl')
        
        training_status['results'] = {
            'best_model': 'Random Forest',
            'accuracy': round(accuracy, 4),
            'cv_accuracy': round(np.mean(cv_scores), 4),
            'class_distribution': dict(new_class_counts),
            'training_samples': len(X_train),
            'testing_samples': len(X_test),
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'binning_info': binning_info
        }
        
        training_status['progress'] = 100
        training_status['message'] = 'Training completed successfully'
        
    except Exception as e:
        training_status['error'] = f'Training failed: {str(e)}'
        print(f"Training error: {str(e)}")
        print(traceback.format_exc())
    finally:
        training_status['is_training'] = False
        if connection and connection.is_connected():
            connection.close()

@app.route('/api/model/train', methods=['POST'])
@require_api_key('model')
def api_model_train():
    global training_status
    
    if training_status['is_training']:
        return jsonify({
            'error': 'Training already in progress',
            'status': 409
        }), 409
    
    try:
        connection = get_db_connection()
        if not connection:
            return jsonify({
                'error': 'Database connection failed',
                'status': 500
            }), 500
        
        cursor = connection.cursor()
        
        # Check total records
        cursor.execute("SELECT COUNT(*) FROM students WHERE stress_level IS NOT NULL")
        total_count = cursor.fetchone()[0]
        
        if total_count < 10:
            return jsonify({
                'error': f'Not enough data for training. Need at least 10 records, found {total_count}',
                'status': 400,
                'required_samples': 10,
                'available_samples': total_count
            }), 400
        
        # Check class distribution
        cursor.execute("""
            SELECT stress_level, COUNT(*) as count 
            FROM students 
            WHERE stress_level IS NOT NULL 
            GROUP BY stress_level 
            ORDER BY stress_level
        """)
        class_distribution = cursor.fetchall()
        class_counts = {str(row[0]): row[1] for row in class_distribution}
        
        # Start training in a separate thread
        thread = threading.Thread(target=train_model)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'message': 'Training started successfully',
            'status': 200,
            'total_samples': total_count,
            'class_distribution': class_counts
        })
        
    except Error as e:
        app.logger.error(f"Database error in training: {str(e)}")
        return jsonify({
            'error': f'Database error: {str(e)}',
            'status': 500
        }), 500
    except Exception as e:
        app.logger.error(f"Unexpected error in training: {str(e)}")
        return jsonify({
            'error': f'Unexpected error: {str(e)}',
            'status': 500
        }), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()


@app.route('/api/model/status', methods=['GET'])
@require_api_key('model')
def api_model_status():
    return jsonify(training_status)

@app.route('/api/model/info', methods=['GET'])
@require_api_key('model')
def api_model_info():
    try:
        pipeline = joblib.load('stress_level_pipeline.pkl')
        return jsonify({
            'model_loaded': True,
            'model_type': type(pipeline.named_steps['model']).__name__,
            'features': list(pipeline.named_steps['preprocessor'].get_feature_names_out())
        })
    except:
        return jsonify({'model_loaded': False})

@app.route('/api/model/reports', methods=['GET'])
@require_api_key('model')
def api_model_reports():
    if training_status['results']:
        return jsonify(training_status['results'])
    else:
        return jsonify({'error': 'No training results available'}), 404

# Additional endpoints
@app.route('/api/heatmap/data', methods=['GET'])
@require_api_key('dashboard')
def api_heatmap_data():
    """Get actual heatmap data from database"""
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor(dictionary=True)
        
        # Get daily average stress levels for the last week
        cursor.execute("""
            SELECT 
                DAYNAME(created_at) as day,
                AVG(stress_level) as avg_stress,
                COUNT(*) as count
            FROM students 
            WHERE created_at >= DATE_SUB(NOW(), INTERVAL 7 DAY)
            GROUP BY DAYNAME(created_at)
            ORDER BY FIELD(day, 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
        """)
        
        heatmap_data = cursor.fetchall()
        
        # Format the data
        days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        result = []
        
        for day in days_order:
            day_data = next((item for item in heatmap_data if item['day'] == day), None)
            if day_data:
                result.append({
                    'day': day[:3],  # Short form (Mon, Tue, etc.)
                    'value': round(float(day_data['avg_stress']), 1),
                    'count': day_data['count']
                })
            else:
                result.append({
                    'day': day[:3],
                    'value': 0.0,
                    'count': 0
                })
        
        return jsonify(result)
        
    except Error as e:
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()


# Add these endpoints to your Flask app:

@app.route('/api/visualization/stress-trend', methods=['GET'])
@require_api_key('dashboard')
def api_stress_trend():
    """Get stress trend data for visualization"""
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor(dictionary=True)
        
        # Get weekly stress trend
        cursor.execute("""
            SELECT DATE(created_at) as date, AVG(stress_level) as avg_stress
            FROM students 
            WHERE created_at >= DATE_SUB(NOW(), INTERVAL 30 DAY)
            GROUP BY DATE(created_at)
            ORDER BY date
        """)
        
        trend_data = cursor.fetchall()
        
        dates = [item['date'].strftime('%Y-%m-%d') for item in trend_data]
        values = [float(item['avg_stress']) for item in trend_data]
        
        return jsonify({
            'labels': dates,
            'values': values,
            'title': '30-Day Stress Trend'
        })
        
    except Error as e:
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

@app.route('/api/visualization/stress-distribution', methods=['GET'])
@require_api_key('dashboard')
def api_stress_distribution():
    """Get stress distribution data"""
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor(dictionary=True)
        
        # Get stress level distribution
        cursor.execute("""
            SELECT 
                CASE 
                    WHEN stress_level <= 3 THEN 'Low'
                    WHEN stress_level <= 7 THEN 'Medium'
                    ELSE 'High'
                END as level,
                COUNT(*) as count
            FROM students 
            WHERE stress_level IS NOT NULL
            GROUP BY 
                CASE 
                    WHEN stress_level <= 3 THEN 'Low'
                    WHEN stress_level <= 7 THEN 'Medium'
                    ELSE 'High'
                END
            ORDER BY level
        """)
        
        distribution_data = cursor.fetchall()
        
        labels = [item['level'] for item in distribution_data]
        values = [int(item['count']) for item in distribution_data]
        
        return jsonify({
            'labels': labels,
            'values': values,
            'title': 'Stress Level Distribution'
        })
        
    except Error as e:
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

@app.route('/api/visualization/department-stress', methods=['GET'])
@require_api_key('dashboard')
def api_department_stress():
    """Get stress by department data"""
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor(dictionary=True)
        
        # Simulate department data (you'll need to add department field to your database)
        cursor.execute("""
            SELECT 
                CASE 
                    WHEN academic_performance >= 90 THEN 'Engineering'
                    WHEN academic_performance >= 80 THEN 'Science'
                    WHEN academic_performance >= 70 THEN 'Business'
                    WHEN academic_performance >= 60 THEN 'Arts'
                    ELSE 'Other'
                END as department,
                AVG(stress_level) as avg_stress,
                COUNT(*) as count
            FROM students 
            WHERE stress_level IS NOT NULL
            GROUP BY 
                CASE 
                    WHEN academic_performance >= 90 THEN 'Engineering'
                    WHEN academic_performance >= 80 THEN 'Science'
                    WHEN academic_performance >= 70 THEN 'Business'
                    WHEN academic_performance >= 60 THEN 'Arts'
                    ELSE 'Other'
                END
            ORDER BY avg_stress DESC
        """)
        
        department_data = cursor.fetchall()
        
        labels = [item['department'] for item in department_data]
        values = [float(item['avg_stress']) for item in department_data]
        counts = [int(item['count']) for item in department_data]
        
        return jsonify({
            'labels': labels,
            'values': values,
            'counts': counts,
            'title': 'Average Stress by Department'
        })
        
    except Error as e:
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

@app.route('/api/visualization/intervention-effectiveness', methods=['GET'])
@require_api_key('dashboard')
def api_intervention_effectiveness():
    """Get intervention effectiveness data"""
    # This is simulated data - you'll need to implement actual intervention tracking
    intervention_data = {
        'labels': ['Counseling', 'Workshops', 'Peer Support', 'Time Management', 'Exercise Programs'],
        'values': [72, 65, 58, 81, 69],
        'title': 'Intervention Effectiveness (%)'
    }
    
    return jsonify(intervention_data)

@app.route('/api/visualization/time-of-day', methods=['GET'])
@require_api_key('dashboard')
def api_time_of_day():
    """Get time of day analysis data"""
    connection = get_db_connection()
    if not connection:
        return jsonify({'error': 'Database connection failed'}), 500
    
    try:
        cursor = connection.cursor(dictionary=True)
        
        # Simulate time of day data (you'll need to add time field to your database)
        cursor.execute("""
            SELECT 
                HOUR(created_at) as hour,
                AVG(stress_level) as avg_stress,
                COUNT(*) as count
            FROM students 
            WHERE created_at >= DATE_SUB(NOW(), INTERVAL 7 DAY)
            GROUP BY HOUR(created_at)
            ORDER BY hour
        """)
        
        time_data = cursor.fetchall()
        
        labels = [f"{item['hour']:02d}:00" for item in time_data]
        values = [float(item['avg_stress']) for item in time_data]
        
        return jsonify({
            'labels': labels,
            'values': values,
            'title': 'Stress Levels by Time of Day'
        })
        
    except Error as e:
        return jsonify({'error': f'Database error: {e}'}), 500
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

@app.route('/api/visualization/stress-triggers', methods=['GET'])
@require_api_key('dashboard')
def api_stress_triggers():
    """Get stress triggers data"""
    # Simulated stress triggers data
    triggers_data = {
        'labels': ['Academic Pressure', 'Financial Stress', 'Sleep Deprivation', 'Social Issues', 'Time Management'],
        'values': [45, 32, 28, 22, 18],
        'title': 'Common Stress Triggers (%)'
    }
    return jsonify(triggers_data)

if __name__ == '__main__':
    app.run(debug=True, port=5000, host='0.0.0.0')