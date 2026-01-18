
import argparse
import os
import glob
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

def smooth_metrics(df, window=50):
    return df.rolling(window=window, min_periods=1).mean()

def load_monitor_data(base_path, experiment_tag):
    """
    Search specifically for monitor.csv files in the structured format:
    results/<experiment_tag>/<algo>/seed_<seed>/logs/train.monitor.csv
    """
    all_data = []
    
    # Path pattern matching our train_baselines.py output
    search_pattern = f"{base_path}/{experiment_tag}/*/seed_*/logs/train.monitor.csv"
    files = glob.glob(search_pattern)
    
    if not files:
        print(f"No log files found matching: {search_pattern}")
        return pd.DataFrame()
        
    print(f"Found {len(files)} log files.")
    
    for file_path in files:
        # file_path example: results/baseline/SAC/seed_1/logs/train.monitor.csv
        parts = file_path.split(os.sep)
        
        # Robustly find indices based on known structure
        try:
            # Assuming structure: .../results/<tag>/<algo>/seed_<seed>/logs/...
            algo_idx = parts.index(experiment_tag) + 1
            algo = parts[algo_idx]
            seed_str = parts[algo_idx + 1] # seed_1
            seed = int(seed_str.split('_')[1])
        except (ValueError, IndexError):
            print(f"Skipping malformed path: {file_path}")
            continue

        # Read CSV, skipping first line (header info comments)
        try:
            df = pd.read_csv(file_path, skiprows=1)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            continue
            
        if df.empty:
            continue
            
        # Add metadata
        df['Algorithm'] = algo
        df['Seed'] = seed
        df['Timesteps'] = df['l'].cumsum() # 'l' is episode length in steps
        df['Reward'] = df['r'] # 'r' is episode reward
        
        # Apply smoothing
        df['Smoothed Reward'] = smooth_metrics(df['r'], window=50)
        
        all_data.append(df)
        
    if not all_data:
        return pd.DataFrame()
        
    return pd.concat(all_data, ignore_index=True)

def plot_learning_curves(df, output_path):
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Plot Mean with Std Error shading
    sns.lineplot(data=df, x="Timesteps", y="Smoothed Reward", hue="Algorithm", errorbar='sd')
    
    plt.title(f"Learning Curves (Smoothed over 50 episodes)")
    plt.xlabel("Total Timesteps")
    plt.ylabel("Average Episode Reward")
    plt.tight_layout()
    
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Plot OceanRL Learning Curves")
    parser.add_argument("--root-dir", type=str, default="results", help="Root results dir")
    parser.add_argument("--tag", type=str, default="baseline", help="Experiment tag to plot")
    parser.add_argument("--algo", type=str, default=None, help="Specific algorithm to plot (SAC, PPO, TD3)")
    parser.add_argument("--output", type=str, default="learning_curves.png", help="Output image file")
    
    args = parser.parse_args()
    
    print(f"Loading data for tag: {args.tag}...")
    df = load_monitor_data(args.root_dir, args.tag)
    
    if df.empty:
        print("No data found to plot.")
        return
        
    print(f"Loaded {len(df)} episodes.")
    
    # Filter by algorithm if requested
    if args.algo:
        df = df[df["Algorithm"] == args.algo]
        if df.empty:
            print(f"No data found for algorithm {args.algo}")
            return
    
    plot_learning_curves(df, args.output)

if __name__ == "__main__":
    main()
