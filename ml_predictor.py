import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.ensemble import GradientBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
import threading
import time
import queue
from pathlib import Path

warnings.filterwarnings('ignore')


class ServerMetricsPredictor:
    """
    ML-based predictor for server metrics with continuous 2-hour forecasting.
    Uses time-based features and recent history patterns.
    Runs prediction pipeline continuously as new data arrives.
    """

    def __init__(self, model_path='models/', data_file='server_metrics.csv',
                 prediction_interval=300, update_interval=3600):
        self.model_path = model_path
        self.data_file = data_file
        self.models = {}
        self.scalers = {}
        self.metrics = ['cpu_usage', 'memory_usage', 'io_write_mbps', 'network_mbps']
        self.lookback_points = 12  # Use last hour of data (12 * 5min intervals)

        # Threading control
        self.prediction_interval = prediction_interval  # Prediction every 5 minutes
        self.update_interval = update_interval  # Retrain models every hour
        self.is_running = False
        self.last_update_time = datetime.now()
        self.prediction_queue = queue.Queue()
        self.alert_queue = queue.Queue()

        # Thresholds for alerts
        self.thresholds = {
            'cpu_usage': 80,
            'memory_usage': 85,
            'io_write_mbps': 400,
            'network_mbps': 800
        }

    def create_time_features(self, timestamps):
        """Extract time-based features from timestamps"""
        df = pd.DataFrame()
        df['hour'] = timestamps.dt.hour
        df['minute'] = timestamps.dt.minute
        df['day_of_week'] = timestamps.dt.dayofweek
        df['is_weekend'] = (timestamps.dt.dayofweek >= 5).astype(int)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        return df

    def create_lag_features(self, series, n_lags=12):
        """Create lagged features from time series"""
        lag_features = {}
        for i in range(1, n_lags + 1):
            lag_features[f'lag_{i}'] = series.shift(i)

        # Add rolling statistics
        lag_features['rolling_mean_6'] = series.rolling(window=6, min_periods=1).mean()
        lag_features['rolling_std_6'] = series.rolling(window=6, min_periods=1).std()
        lag_features['rolling_min_6'] = series.rolling(window=6, min_periods=1).min()
        lag_features['rolling_max_6'] = series.rolling(window=6, min_periods=1).max()

        return pd.DataFrame(lag_features)

    def prepare_training_data(self, df, target_metric):
        """Prepare features and target for training"""
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)

        # Time features
        time_features = self.create_time_features(df['timestamp'])

        # Lag features for all metrics
        lag_features_list = []
        for metric in self.metrics:
            lag_features = self.create_lag_features(df[metric], n_lags=self.lookback_points)
            lag_features.columns = [f'{metric}_{col}' for col in lag_features.columns]
            lag_features_list.append(lag_features)  

        # Combine all features
        X = pd.concat([time_features] + lag_features_list, axis=1)
        y = df[target_metric]

        # Remove rows with NaN
        valid_idx = X.notna().all(axis=1)
        X = X[valid_idx].reset_index(drop=True)
        y = y[valid_idx].reset_index(drop=True)

        return X, y

    def train_models(self, df=None):
        """Train prediction models for all metrics using LightGBM."""
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Training models...")

        if df is None:
            if not Path(self.data_file).exists():
                print(f"Error: {self.data_file} not found")
                return False
            df = pd.read_csv(self.data_file)

        if len(df) < 50:
            print("Warning: Not enough data to train models")
            return False

        print(f"Training on {len(df)} data points...")

        for metric in self.metrics:
            try:
                X, y = self.prepare_training_data(df, metric)

                if len(X) < 10:
                    print(f"Skipping {metric}: insufficient valid data")
                    continue

                # **LightGBM does not require feature scaling, so we can skip this step.**
                # X_scaled = X  # Use original data directly, or just remove the scaling step

                # Train LightGBM model
                # Parameters are similar to GradientBoostingRegressor, but often with better performance.
                model = LGBMRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=5,
                    random_state=42
                )
                model.fit(X, y) # Fit the model on the unscaled data

                self.models[metric] = model
                # Since we removed scaling, we no longer need to save the scaler for LightGBM.
                # self.scalers[metric] = scaler

                score = model.score(X, y)
                print(f"  ✓ {metric}: R² = {score:.4f}")
            except Exception as e:
                print(f"  ✗ Error training {metric}: {str(e)}")

        self.save_models()
        print("Models saved successfully!\n")
        return True

    def save_models(self):
        """Save trained models and scalers"""
        Path(self.model_path).mkdir(parents=True, exist_ok=True)

        for metric in self.metrics:
            if metric in self.models:
                joblib.dump(self.models[metric], f'{self.model_path}{metric}_model.pkl')
                #joblib.dump(self.scalers[metric], f'{self.model_path}{metric}_scaler.pkl')
        print(f"Successfully saved model for {metric}")

    def load_models(self):
        """Load trained models and scalers"""
        for metric in self.metrics:
            try:
                self.models[metric] = joblib.load(f'{self.model_path}{metric}_model.pkl')
                #self.scalers[metric] = joblib.load(f'{self.model_path}{metric}_scaler.pkl')
            except FileNotFoundError:
                print(f"Model files for {metric} not found. Please train models first.")
                return False

        print("Models loaded successfully!\n")
        return True

    def predict_next_hours(self, df, hours=2, interval_minutes=10):
        """Generate predictions for next N hours"""
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').tail(200)

        n_future = (hours * 60) // interval_minutes
        last_timestamp = df['timestamp'].max()

        future_timestamps = [
            last_timestamp + timedelta(minutes=(i + 1) * interval_minutes)
            for i in range(n_future)
        ]

        predictions = {'timestamp': future_timestamps}

        for metric in self.metrics:
            if metric not in self.models:
                print(f"Warning: Model for {metric} not available")
                continue

            metric_predictions = []
            current_df = df.copy()

            for future_ts in future_timestamps:
                try:
                    time_features = self.create_time_features(pd.Series([future_ts]))

                    lag_features_list = []
                    for m in self.metrics:
                        lag_features = self.create_lag_features(
                            current_df[m],
                            n_lags=self.lookback_points
                        )
                        lag_features.columns = [f'{m}_{col}' for col in lag_features.columns]
                        lag_features_list.append(lag_features.tail(1))

                    X = pd.concat(
                        [time_features.reset_index(drop=True)] +
                        [lf.reset_index(drop=True) for lf in lag_features_list],
                        axis=1
                    )

                    # Directly use X without scaling
                    pred = self.models[metric].predict(X)[0]

                    # Clip to valid range
                    if 'usage' in metric:
                        pred = np.clip(pred, 0, 100)
                    else:
                        pred = np.clip(pred, 0, 1000)

                    metric_predictions.append(pred)

                    # Update current_df for next iteration
                    new_row = {
                        'timestamp': future_ts,
                        **{m: pred if m == metric else current_df[m].iloc[-1]
                           for m in self.metrics}
                    }
                    current_df = pd.concat(
                        [current_df, pd.DataFrame([new_row])],
                        ignore_index=True
                    )
                except Exception as e:
                    print(f"Prediction error for {metric}: {str(e)}")
                    metric_predictions.append(np.nan)

            predictions[f'{metric}_predicted'] = metric_predictions

        return pd.DataFrame(predictions)

    def check_threshold_alerts(self, pred_df):
        """Check if predicted values exceed thresholds"""
        alerts = []

        for metric, threshold in self.thresholds.items():
            pred_col = f'{metric}_predicted'
            if pred_col in pred_df.columns:
                exceeds = pred_df[pred_df[pred_col] > threshold]

                if len(exceeds) > 0:
                    first_exceed = exceeds.iloc[0]
                    max_exceed = exceeds.loc[exceeds[pred_col].idxmax()]

                    time_until_threshold = (first_exceed['timestamp'] -
                                            datetime.now()).total_seconds() / 60

                    alerts.append({
                        'timestamp': datetime.now(),
                        'metric': metric,
                        'threshold': threshold,
                        'first_exceed_time': first_exceed['timestamp'],
                        'minutes_until_threshold': time_until_threshold,
                        'first_exceed_value': first_exceed[pred_col],
                        'max_predicted_value': max_exceed[pred_col],
                        'max_value_time': max_exceed['timestamp']
                    })

        return alerts

    def run_prediction_loop(self):
        """Continuous prediction loop"""
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting prediction loop...\n")

        while self.is_running:
            try:
                # Load latest data
                if not Path(self.data_file).exists():
                    print(f"Waiting for data file: {self.data_file}")
                    time.sleep(10)
                    continue

                df = pd.read_csv(self.data_file)

                # Check if models need retraining (every hour)
                if (datetime.now() - self.last_update_time).total_seconds() > self.update_interval:
                    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Periodic model update...")
                    self.train_models(df)
                    self.last_update_time = datetime.now()

                # Generate predictions
                if len(self.models) == len(self.metrics):
                    pred_df = self.predict_next_hours(df, hours=2, interval_minutes=10)

                    # Save predictions
                    pred_df.to_csv('predicted_metrics.csv', index=False)

                    # Check for alerts
                    alerts = self.check_threshold_alerts(pred_df)

                    # Log predictions
                    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    print(f"[{ts}] Predictions updated | Data points: {len(df)} | Alerts: {len(alerts)}")

                    if alerts:
                        for alert in alerts:
                            print(f"  ⚠️  {alert['metric']}: {alert['first_exceed_value']:.2f} "
                                  f"(threshold: {alert['threshold']}) "
                                  f"in {alert['minutes_until_threshold']:.1f} min")

                    # Put in queue for external monitoring
                    self.prediction_queue.put({
                        'timestamp': datetime.now(),
                        'predictions': pred_df,
                        'alerts': alerts
                    })
                    if alerts:
                        self.alert_queue.put(alerts)
                else:
                    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Models not fully loaded")

                # Sleep until next prediction
                time.sleep(self.prediction_interval)

            except Exception as e:
                print(f"Error in prediction loop: {str(e)}")
                time.sleep(self.prediction_interval)

    def start(self, initial_train=True):
        """Start the continuous prediction system"""
        if initial_train:
            print("=" * 60)
            print("INITIAL MODEL TRAINING")
            print("=" * 60)
            if not self.train_models():
                print("Failed to train models. Exiting.")
                return
        else:
            print("=" * 60)
            print("LOADING PRE-TRAINED MODELS")
            print("=" * 60)
            if not self.load_models():
                print("Failed to load models. Exiting.")
                return

        self.is_running = True
        prediction_thread = threading.Thread(target=self.run_prediction_loop, daemon=True)
        prediction_thread.start()

        print("=" * 60)
        print("CONTINUOUS PREDICTION SYSTEM STARTED")
        print("=" * 60)
        print(f"Prediction interval: {self.prediction_interval} seconds")
        print(f"Model update interval: {self.update_interval} seconds")
        print("Press Ctrl+C to stop\n")

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\nShutting down...")
            self.stop()

    def stop(self):
        """Stop the prediction system"""
        self.is_running = False
        print("Prediction system stopped.")

    def get_latest_predictions(self):
        """Get the most recent predictions"""
        try:
            return self.prediction_queue.get_nowait()
        except queue.Empty:
            return None

    def get_latest_alerts(self):
        """Get the most recent alerts"""
        try:
            return self.alert_queue.get_nowait()
        except queue.Empty:
            return None


if __name__ == "__main__":
    # Create predictor instance
    predictor = ServerMetricsPredictor(
        prediction_interval=300,  # Predict every 5 minutes
        update_interval=3600  # Retrain models every hour
    )

    # Start continuous monitoring (initial_train=False to use pre-trained models)
    predictor.start(initial_train=True)