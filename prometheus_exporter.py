from prometheus_client import start_http_server, Gauge, CollectorRegistry
import pandas as pd
import time
from datetime import datetime
import threading
from pathlib import Path


class PrometheusMetricsExporter:
    """
    Exposes both current and predicted metrics to Prometheus.
    Provides separate metrics for actual vs predicted values with timestamps.
    """

    def __init__(self, port=8000, prediction_port=8001, model_path='models/'):
        self.port = port
        self.prediction_port = prediction_port
        self.model_path = model_path
        self.data_file = 'server_metrics.csv'

        # Import predictor here to avoid circular dependency
        from ml_predictor import ServerMetricsPredictor
        self.predictor = ServerMetricsPredictor(model_path=model_path)

        # Create separate registries for current and predicted metrics
        self.current_registry = CollectorRegistry()
        self.prediction_registry = CollectorRegistry()

        # Current metrics gauges
        self.current_cpu = Gauge('server_cpu_usage_percent',
                                 'Current CPU usage percentage',
                                 registry=self.current_registry)
        self.current_memory = Gauge('server_memory_usage_percent',
                                    'Current memory usage percentage',
                                    registry=self.current_registry)
        self.current_io = Gauge('server_io_write_mbps',
                                'Current I/O write in MB/s',
                                registry=self.current_registry)
        self.current_network = Gauge('server_network_mbps',
                                     'Current network traffic in Mbps',
                                     registry=self.current_registry)

        # Timestamp of last update
        self.current_timestamp = Gauge('server_metrics_timestamp',
                                       'Unix timestamp of last metric update',
                                       registry=self.current_registry)

        # Predicted metrics gauges with time offset labels
        self.predicted_cpu = Gauge('server_cpu_usage_predicted_percent',
                                   'Predicted CPU usage percentage',
                                   ['minutes_ahead'],
                                   registry=self.prediction_registry)
        self.predicted_memory = Gauge('server_memory_usage_predicted_percent',
                                      'Predicted memory usage percentage',
                                      ['minutes_ahead'],
                                      registry=self.prediction_registry)
        self.predicted_io = Gauge('server_io_write_predicted_mbps',
                                  'Predicted I/O write in MB/s',
                                  ['minutes_ahead'],
                                  registry=self.prediction_registry)
        self.predicted_network = Gauge('server_network_predicted_mbps',
                                       'Predicted network traffic in Mbps',
                                       ['minutes_ahead'],
                                       registry=self.prediction_registry)

        # Alert metrics
        self.alert_cpu_threshold = Gauge('server_alert_cpu_threshold_minutes',
                                         'Minutes until CPU threshold breach (-1 = no alert)',
                                         registry=self.prediction_registry)
        self.alert_memory_threshold = Gauge('server_alert_memory_threshold_minutes',
                                            'Minutes until memory threshold breach (-1 = no alert)',
                                            registry=self.prediction_registry)
        self.alert_io_threshold = Gauge('server_alert_io_threshold_minutes',
                                        'Minutes until I/O threshold breach (-1 = no alert)',
                                        registry=self.prediction_registry)
        self.alert_network_threshold = Gauge('server_alert_network_threshold_minutes',
                                             'Minutes until network threshold breach (-1 = no alert)',
                                             registry=self.prediction_registry)

        # Alert counter metrics
        self.active_alerts = Gauge('server_active_alerts_count',
                                   'Number of active alerts',
                                   registry=self.prediction_registry)

    def load_current_metrics(self, data_file='server_metrics.csv'):
        """Load latest metrics from CSV"""
        try:
            if not Path(data_file).exists():
                print(f"Warning: Data file {data_file} not found")
                return None

            df = pd.read_csv(data_file)
            if len(df) > 0:
                latest = df.iloc[-1]
                return {
                    'cpu_usage': float(latest['cpu_usage']),
                    'memory_usage': float(latest['memory_usage']),
                    'io_write_mbps': float(latest['io_write_mbps']),
                    'network_mbps': float(latest['network_mbps']),
                    'timestamp': pd.to_datetime(latest['timestamp'])
                }
        except Exception as e:
            print(f"Error loading current metrics: {e}")
        return None

    def update_current_metrics(self, data_file='server_metrics.csv'):
        """Update Prometheus with current metrics"""
        metrics = self.load_current_metrics(data_file)
        if metrics:
            self.current_cpu.set(metrics['cpu_usage'])
            self.current_memory.set(metrics['memory_usage'])
            self.current_io.set(metrics['io_write_mbps'])
            self.current_network.set(metrics['network_mbps'])
            self.current_timestamp.set(metrics['timestamp'].timestamp())
            return True
        return False

    def update_predicted_metrics(self, data_file='server_metrics.csv'):
        """Update Prometheus with predicted metrics"""
        try:
            # Load data from CSV
            if not Path(data_file).exists():
                print(f"Warning: Data file {data_file} not found")
                return False, []

            df = pd.read_csv(data_file)
            if len(df) == 0:
                print("Warning: No data in CSV file")
                return False, []

            # Generate predictions for next 2 hours
            pred_df = self.predictor.predict_next_hours(
                df=df,  # Pass DataFrame directly
                hours=2,
                interval_minutes=10
            )

            if pred_df is None or len(pred_df) == 0:
                print("Warning: No predictions generated")
                return False, []

            # Calculate minutes ahead for each prediction
            now = datetime.now()

            # Clear previous predicted metrics by creating new gauge values
            # Update predicted metrics with time labels
            for idx, row in pred_df.iterrows():
                try:
                    minutes_ahead = int((row['timestamp'] - now).total_seconds() / 60)

                    if 'cpu_usage_predicted' in row and pd.notna(row['cpu_usage_predicted']):
                        self.predicted_cpu.labels(minutes_ahead=str(minutes_ahead)).set(
                            float(row['cpu_usage_predicted']))

                    if 'memory_usage_predicted' in row and pd.notna(row['memory_usage_predicted']):
                        self.predicted_memory.labels(minutes_ahead=str(minutes_ahead)).set(
                            float(row['memory_usage_predicted']))

                    if 'io_write_mbps_predicted' in row and pd.notna(row['io_write_mbps_predicted']):
                        self.predicted_io.labels(minutes_ahead=str(minutes_ahead)).set(
                            float(row['io_write_mbps_predicted']))

                    if 'network_mbps_predicted' in row and pd.notna(row['network_mbps_predicted']):
                        self.predicted_network.labels(minutes_ahead=str(minutes_ahead)).set(
                            float(row['network_mbps_predicted']))
                except Exception as e:
                    print(f"Error processing prediction row {idx}: {e}")
                    continue

            # Check for threshold alerts
            alerts = self.predictor.check_threshold_alerts(pred_df)

            # Reset alert metrics
            self.alert_cpu_threshold.set(-1)  # -1 means no alert
            self.alert_memory_threshold.set(-1)
            self.alert_io_threshold.set(-1)
            self.alert_network_threshold.set(-1)

            # Set alert metrics
            for alert in alerts:
                try:
                    minutes = float(alert['minutes_until_threshold'])

                    if alert['metric'] == 'cpu_usage':
                        self.alert_cpu_threshold.set(minutes)
                    elif alert['metric'] == 'memory_usage':
                        self.alert_memory_threshold.set(minutes)
                    elif alert['metric'] == 'io_write_mbps':
                        self.alert_io_threshold.set(minutes)
                    elif alert['metric'] == 'network_mbps':
                        self.alert_network_threshold.set(minutes)
                except Exception as e:
                    print(f"Error processing alert: {e}")
                    continue

            self.active_alerts.set(len(alerts))
            return True, alerts

        except Exception as e:
            print(f"Error updating predictions: {e}")
            import traceback
            traceback.print_exc()
            return False, []

    def run_current_metrics_server(self, data_file='server_metrics.csv', update_interval=30):
        """Run server for current metrics"""
        print(f"Starting current metrics server on port {self.port}...")
        start_http_server(self.port, registry=self.current_registry)
        print(f"✓ Current metrics available at http://localhost:{self.port}/metrics\n")

        while True:
            try:
                success = self.update_current_metrics(data_file)
                if success:
                    metrics = self.load_current_metrics(data_file)
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Updated current metrics | "
                          f"CPU: {metrics['cpu_usage']:.1f}% | "
                          f"MEM: {metrics['memory_usage']:.1f}% | "
                          f"IO: {metrics['io_write_mbps']:.1f} MB/s | "
                          f"NET: {metrics['network_mbps']:.1f} Mbps")
            except Exception as e:
                print(f"Error in current metrics server: {e}")

            time.sleep(update_interval)

    def run_prediction_server(self, data_file='server_metrics.csv', update_interval=300):
        """Run server for predicted metrics"""
        print(f"Starting prediction metrics server on port {self.prediction_port}...")
        start_http_server(self.prediction_port, registry=self.prediction_registry)
        print(f"✓ Predicted metrics available at http://localhost:{self.prediction_port}/metrics\n")

        # Load models
        try:
            print("Loading pre-trained models...")
            self.predictor.load_models()
            print("✓ Models loaded successfully\n")
        except Exception as e:
            print(f"Models not found: {e}")
            print("Training models first... (this may take a moment)\n")
            try:
                self.predictor.train_models(data_file)
                print("✓ Models trained successfully\n")
            except Exception as train_err:
                print(f"Error training models: {train_err}")
                return

        while True:
            try:
                success, alerts = self.update_predicted_metrics(data_file)
                if success:
                    timestamp = datetime.now().strftime('%H:%M:%S')
                    print(f"[{timestamp}] Predictions updated | Active alerts: {len(alerts)}")

                    if alerts:
                        print(f"  ⚠️  Alert(s) detected:")
                        for alert in alerts:
                            print(f"    - {alert['metric']}: "
                                  f"{alert['first_exceed_value']:.2f} "
                                  f"(threshold: {alert['threshold']}) "
                                  f"in {alert['minutes_until_threshold']:.0f} min")
            except Exception as e:
                print(f"Error in prediction server: {e}")

            time.sleep(update_interval)

    def run(self, data_file='server_metrics.csv',
            current_update_interval=30,
            prediction_update_interval=300):
        """Run both servers in separate threads"""

        # Thread for current metrics
        current_thread = threading.Thread(
            target=self.run_current_metrics_server,
            args=(data_file, current_update_interval),
            daemon=True
        )

        # Thread for predictions
        prediction_thread = threading.Thread(
            target=self.run_prediction_server,
            args=(data_file, prediction_update_interval),
            daemon=True
        )

        print("=" * 70)
        print("PROMETHEUS METRICS EXPORTER FOR SERVER MONITORING")
        print("=" * 70)
        print()

        current_thread.start()
        time.sleep(2)  # Small delay to start servers sequentially
        prediction_thread.start()

        print("\n" + "=" * 70)
        print("SERVERS RUNNING")
        print("=" * 70)
        print(f"Current metrics:    http://localhost:{self.port}/metrics")
        print(f"Predicted metrics:  http://localhost:{self.prediction_port}/metrics")
        print(f"\nUpdate intervals:")
        print(f"  Current metrics:  every {current_update_interval}s")
        print(f"  Predictions:      every {prediction_update_interval}s")
        print("\nPrometheus config targets:")
        print(f"  Current:   localhost:{self.port}")
        print(f"  Predicted: localhost:{self.prediction_port}")
        print("\nPress Ctrl+C to stop")
        print("=" * 70 + "\n")

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\nShutting down servers...")


if __name__ == "__main__":
    exporter = PrometheusMetricsExporter(
        port=8000,  # Port for current metrics
        prediction_port=8001  # Port for predicted metrics
    )

    # Run both servers
    # Current metrics update every 30 seconds
    # Predictions update every 5 minutes (300 seconds)
    exporter.run(
        data_file='server_metrics.csv',
        current_update_interval=30,
        prediction_update_interval=300
    )