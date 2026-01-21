"""
Breast Cancer Prediction Web Application
========================================
This Flask application provides a web interface for breast cancer prediction
using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

Features:
- User registration and login
- Manual feature input for prediction
- Prediction history tracking
- SQLite database for data storage
"""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import os
from datetime import datetime
import numpy as np
import tensorflow as tf
from tensorflow import keras
import json
import joblib

# ============================================
# APPLICATION CONFIGURATION
# ============================================

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-this-in-production'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Model configuration
MODEL_PATH = 'Model.h5'
SCALER_PATH = 'scaler.pkl'
FEATURE_NAMES_PATH = 'feature_names.json'

# ============================================
# DATABASE SETUP
# ============================================

def init_db():
    """
    Initialize the SQLite database with required tables.
    """
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    
    # Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Predictions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            prediction_result TEXT NOT NULL,
            confidence REAL NOT NULL,
            features TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    conn.commit()
    conn.close()
    print("✅ Database initialized successfully")


# ============================================
# MODEL LOADING
# ============================================

def load_model_and_scaler():
    """
    Load the trained Keras model, scaler, and feature names.
    """
    model = None
    scaler = None
    feature_names = []
    
    try:
        model = keras.models.load_model(MODEL_PATH)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
    
    try:
        scaler = joblib.load(SCALER_PATH)
        print("✅ Scaler loaded successfully")
    except Exception as e:
        print(f"❌ Error loading scaler: {e}")
    
    try:
        with open(FEATURE_NAMES_PATH, 'r') as f:
            feature_names = json.load(f)
        print(f"✅ Feature names loaded ({len(feature_names)} features)")
    except Exception as e:
        print(f"❌ Error loading feature names: {e}")
    
    return model, scaler, feature_names


# Global variables
model = None
scaler = None
feature_names = []


# ============================================
# HELPER FUNCTIONS
# ============================================

def get_db_connection():
    """
    Create a database connection.
    """
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    return conn


# ============================================
# AUTHENTICATION ROUTES
# ============================================

@app.route('/')
def index():
    """
    Home page - shows login/register or main interface based on session.
    """
    if 'user_id' in session:
        return render_template('index.html', 
                             logged_in=True, 
                             username=session.get('username'),
                             feature_names=feature_names)
    return render_template('index.html', logged_in=False)


@app.route('/register', methods=['POST'])
def register():
    """
    Handle user registration.
    """
    try:
        data = request.get_json()
        username = data.get('username')
        email = data.get('email')
        password = data.get('password')
        
        # Validation
        if not username or not email or not password:
            return jsonify({'success': False, 'message': 'All fields are required'}), 400
        
        # Hash password
        password_hash = generate_password_hash(password)
        
        # Insert into database
        conn = get_db_connection()
        try:
            conn.execute(
                'INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)',
                (username, email, password_hash)
            )
            conn.commit()
            
            # Get user id
            user = conn.execute('SELECT id FROM users WHERE username = ?', (username,)).fetchone()
            
            # Create session
            session['user_id'] = user['id']
            session['username'] = username
            
            return jsonify({'success': True, 'message': 'Registration successful'})
        
        except sqlite3.IntegrityError:
            return jsonify({'success': False, 'message': 'Username or email already exists'}), 400
        
        finally:
            conn.close()
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/login', methods=['POST'])
def login():
    """
    Handle user login.
    """
    try:
        data = request.get_json()
        username = data.get('username')
        password = data.get('password')
        
        # Validation
        if not username or not password:
            return jsonify({'success': False, 'message': 'Username and password are required'}), 400
        
        # Check credentials
        conn = get_db_connection()
        user = conn.execute(
            'SELECT id, username, password_hash FROM users WHERE username = ?',
            (username,)
        ).fetchone()
        conn.close()
        
        if user and check_password_hash(user['password_hash'], password):
            # Create session
            session['user_id'] = user['id']
            session['username'] = user['username']
            return jsonify({'success': True, 'message': 'Login successful'})
        else:
            return jsonify({'success': False, 'message': 'Invalid username or password'}), 401
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/logout')
def logout():
    """
    Handle user logout.
    """
    session.clear()
    return redirect(url_for('index'))


# ============================================
# PREDICTION ROUTES
# ============================================

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle feature input and prediction.
    """
    # Check if user is logged in
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': 'Please login first'}), 401
    
    # Check if model is loaded
    if model is None or scaler is None:
        return jsonify({'success': False, 'message': 'Model not loaded'}), 500
    
    try:
        # Get features from request
        data = request.get_json()
        features_dict = data.get('features', {})
        
        if not features_dict:
            return jsonify({'success': False, 'message': 'No features provided'}), 400
        
        # Extract features in correct order
        features = []
        for feature_name in feature_names:
            value = features_dict.get(feature_name)
            if value is None or value == '':
                return jsonify({'success': False, 'message': f'Missing value for {feature_name}'}), 400
            try:
                features.append(float(value))
            except ValueError:
                return jsonify({'success': False, 'message': f'Invalid value for {feature_name}'}), 400
        
        # Convert to numpy array
        features_array = np.array(features).reshape(1, -1)
        
        # Scale features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction_prob = model.predict(features_scaled, verbose=0)[0][0]
        
        # Interpret result
        if prediction_prob > 0.5:
            result = 'malignant'
            result_text = 'Malignant (Cancerous)'
            confidence = float(prediction_prob * 100)
        else:
            result = 'benign'
            result_text = 'Benign (Non-cancerous)'
            confidence = float((1 - prediction_prob) * 100)
        
        # Save to database
        conn = get_db_connection()
        conn.execute(
            'INSERT INTO predictions (user_id, prediction_result, confidence, features) VALUES (?, ?, ?, ?)',
            (session['user_id'], result, confidence, json.dumps(features_dict))
        )
        conn.commit()
        conn.close()
        
        # Return result
        return jsonify({
            'success': True,
            'result': result_text,
            'confidence': round(confidence, 2),
            'raw_probability': float(prediction_prob)
        })
    
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error processing prediction: {str(e)}'}), 500


@app.route('/history')
def history():
    """
    Get prediction history for the logged-in user.
    """
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': 'Please login first'}), 401
    
    try:
        conn = get_db_connection()
        predictions = conn.execute(
            'SELECT prediction_result, confidence, created_at FROM predictions WHERE user_id = ? ORDER BY created_at DESC LIMIT 20',
            (session['user_id'],)
        ).fetchall()
        conn.close()
        
        # Convert to list of dictionaries
        history_list = []
        for pred in predictions:
            history_list.append({
                'result': pred['prediction_result'],
                'confidence': round(pred['confidence'], 2),
                'date': pred['created_at']
            })
        
        return jsonify({'success': True, 'history': history_list})
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/get_feature_names')
def get_feature_names():
    """
    Return the list of feature names for the frontend.
    """
    return jsonify({'success': True, 'features': feature_names})


# ============================================
# ERROR HANDLERS
# ============================================

@app.errorhandler(404)
def not_found(e):
    """
    Handle 404 errors.
    """
    return render_template('index.html'), 404


@app.errorhandler(500)
def server_error(e):
    """
    Handle server errors.
    """
    return jsonify({'success': False, 'message': 'Internal server error'}), 500


# ============================================
# APPLICATION STARTUP
# ============================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🏥 BREAST CANCER PREDICTION WEB APPLICATION")
    print("="*70)
    
    # Initialize database
    print("\n[1/2] Initializing database...")
    init_db()
    
    # Load model, scaler, and feature names
    print("\n[2/2] Loading AI model and components...")
    model, scaler, feature_names = load_model_and_scaler()
    
    if model is None or scaler is None or not feature_names:
        print("\n⚠️  WARNING: Some components not loaded!")
        print("Please ensure the following files are in the project directory:")
        print("  - Model.h5")
        print("  - scaler.pkl")
        print("  - feature_names.json")
        print("\nThe application will start but predictions won't work without these files.\n")
    
    print("\n" + "="*70)
    print("✅ APPLICATION READY")
    print("="*70)
    print("\n🌐 Starting Flask server...")
    print("   Local: http://127.0.0.1:5000")
    print("\nPress CTRL+C to quit\n")
    
    # Run the application
    app.run(debug=True, host='0.0.0.0', port=5000)