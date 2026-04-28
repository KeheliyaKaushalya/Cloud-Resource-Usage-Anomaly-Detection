import pytest
import pandas as pd
import numpy as np
from src.preprocess import preprocess_data
from src.models import load_model
import joblib

class TestInputValidation:
    
    @pytest.fixture
    def sample_input(self):
        return {
            'CPU_Usage': 75.5,
            'Memory_Usage': 60.2,
            'Disk_IO': 120.3,
            'Network_IO': 80.1,
            'Workload_Type': 'Batch',
            'User_ID': 'user_001',
            'timestamp': '2026-04-27 10:30:00'
        }
    
    def test_valid_input(self, sample_input):
        """Test valid input passes validation"""
        df = pd.DataFrame([sample_input])
        assert len(df) == 1
        assert df['CPU_Usage'].iloc[0] >= 0
        assert df['CPU_Usage'].iloc[0] <= 100
    
    def test_invalid_cpu_range(self, sample_input):
        """Test CPU usage out of range"""
        sample_input['CPU_Usage'] = 150  # Invalid
        df = pd.DataFrame([sample_input])
        with pytest.raises(ValueError):
            validate_ranges(df)
    
    def test_missing_features(self, sample_input):
        """Test missing required features"""
        del sample_input['CPU_Usage']
        df = pd.DataFrame([sample_input])
        with pytest.raises(KeyError):
            preprocess_data(df)
    
    def test_null_values(self, sample_input):
        """Test null value handling"""
        sample_input['Memory_Usage'] = np.nan
        df = pd.DataFrame([sample_input])
        assert df.isnull().sum().sum() > 0
    
    def test_prediction_output(self, sample_input):
        """Test prediction output format"""
        model = load_model()
        df = pd.DataFrame([sample_input])
        
        # Preprocess
        df_processed = preprocess_data(df)
        
        # Predict
        prediction = model.predict(df_processed)
        probabilities = model.predict_proba(df_processed)
        
        assert prediction[0] in [0, 1]
        assert len(probabilities[0]) == 2
        assert 0 <= probabilities[0][1] <= 1

def validate_ranges(df):
    """Validate metric ranges"""
    if not ((df['CPU_Usage'] >= 0) & (df['CPU_Usage'] <= 100)).all():
        raise ValueError("CPU Usage must be between 0 and 100")
    if not ((df['Memory_Usage'] >= 0) & (df['Memory_Usage'] <= 100)).all():
        raise ValueError("Memory Usage must be between 0 and 100")
    return True