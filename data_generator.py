import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import time
import json
import os


class ServerMetricsGenerator:
    """
    Generates realistic server metrics with patterns:
    - Daily cycles (business hours usage)
    - Weekly patterns (weekday vs weekend)
    - Random noise and occasional spikes
    """

    def __init__(self, output_file='server_metrics.csv'):
        self.output_file = output_file
        self.start_time = datetime.now()

    def generate_cpu_usage(self, timestamps):
        """Generate CPU usage with daily patterns"""
        hours = np.array([ts.hour + ts.minute / 60 for ts in timestamps])

        # Base pattern: higher during business hours (9-17)
        base = 50 + 30 * np.sin((hours - 6) * np.pi / 12)

        # Weekly pattern: lower on weekends
        weekday_factor = np.array([0.7 if ts.weekday() >= 5 else 1.0 for ts in timestamps])
        base = base * weekday_factor

        # Add noise and occasional spikes
        noise = np.random.normal(0, 5, len(timestamps))
        spikes = np.random.choice([0, 20], size=len(timestamps), p=[0.95, 0.05])

        cpu = np.clip(base + noise + spikes, 0, 100)
        return cpu

    def generate_memory_usage(self, timestamps, cpu_usage):
        """Generate memory usage (correlated with CPU)"""
        # Memory tends to follow CPU but with slower changes
        base = 40 + 0.3 * cpu_usage

        # Add gradual drift (memory leaks simulation)
        drift = np.linspace(0, 10, len(timestamps))

        # Add noise
        noise = np.random.normal(0, 3, len(timestamps))

        memory = np.clip(base + drift + noise, 0, 100)
        return memory

    def generate_io_write(self, timestamps, cpu_usage):
        """Generate I/O write operations (MB/s)"""
        # I/O correlates with CPU activity
        base = 50 + 0.5 * cpu_usage

        # Add burst patterns
        bursts = np.random.choice([0, 50, 100], size=len(timestamps), p=[0.85, 0.10, 0.05])

        # Add noise
        noise = np.random.normal(0, 10, len(timestamps))

        io_write = np.clip(base + bursts + noise, 0, 500)
        return io_write

    def generate_network_traffic(self, timestamps, cpu_usage):
        """Generate network traffic (Mbps)"""
        hours = np.array([ts.hour + ts.minute / 60 for ts in timestamps])

        # Higher traffic during business hours
        base = 100 + 100 * np.sin((hours - 6) * np.pi / 12)

        # Correlate with CPU
        cpu_component = 0.4 * cpu_usage

        # Add noise and spikes
        noise = np.random.normal(0, 15, len(timestamps))
        spikes = np.random.choice([0, 100], size=len(timestamps), p=[0.92, 0.08])

        network = np.clip(base + cpu_component + noise + spikes, 0, 1000)
        return network

    def generate_historical_data(self, days=7, interval_minutes=5):
        """Generate historical data for training"""
        num_points = days * 24 * 60 // interval_minutes

        timestamps = [
            self.start_time - timedelta(days=days) + timedelta(minutes=i * interval_minutes)
            for i in range(num_points)
        ]

        cpu = self.generate_cpu_usage(timestamps)
        memory = self.generate_memory_usage(timestamps, cpu)
        io_write = self.generate_io_write(timestamps, cpu)
        network = self.generate_network_traffic(timestamps, cpu)

        df = pd.DataFrame({
            'timestamp': timestamps,
            'cpu_usage': cpu,
            'memory_usage': memory,
            'io_write_mbps': io_write,
            'network_mbps': network
        })

        df.to_csv(self.output_file, index=False)
        print(f"Generated {len(df)} historical records in {self.output_file}")
        return df

    def generate_realtime_metrics(self):
        """Generate single data point for current time"""
        timestamp = datetime.now()

        cpu = self.generate_cpu_usage([timestamp])[0]
        memory = self.generate_memory_usage([timestamp], np.array([cpu]))[0]
        io_write = self.generate_io_write([timestamp], np.array([cpu]))[0]
        network = self.generate_network_traffic([timestamp], np.array([cpu]))[0]

        return {
            'timestamp': timestamp,
            'cpu_usage': cpu,
            'memory_usage': memory,
            'io_write_mbps': io_write,
            'network_mbps': network
        }

    def continuous_generation(self, interval_seconds=30):
        """Continuously generate and append metrics"""
        print(f"Starting continuous metric generation (interval: {interval_seconds}s)")
        print("Press Ctrl+C to stop")

        try:
            while True:
                metrics = self.generate_realtime_metrics()

                # Append to CSV
                df = pd.DataFrame([metrics])
                df.to_csv(self.output_file, mode='a',
                          header=not os.path.exists(self.output_file),
                          index=False)

                print(f"{metrics['timestamp'].strftime('%Y-%m-%d %H:%M:%S')} | "
                      f"CPU: {metrics['cpu_usage']:.1f}% | "
                      f"Memory: {metrics['memory_usage']:.1f}% | "
                      f"I/O: {metrics['io_write_mbps']:.1f} MB/s | "
                      f"Network: {metrics['network_mbps']:.1f} Mbps")

                time.sleep(interval_seconds)

        except KeyboardInterrupt:
            print("\nStopped metric generation")


if __name__ == "__main__":
    generator = ServerMetricsGenerator()

    # Generate historical data for training
    print("Generating historical data...")
    generator.generate_historical_data(days=7, interval_minutes=1)

    # Start continuous generation (comment out if you just want historical data)
    generator.continuous_generation(interval_seconds=30)