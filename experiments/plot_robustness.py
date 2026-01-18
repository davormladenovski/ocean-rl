
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import glob

def main():
    # Load all robustness CSVs
    files = glob.glob("results/robustness_*.csv")
    if not files:
        print("No robustness results found.")
        return

    dfs = []
    for f in files:
        dfs.append(pd.read_csv(f))
    
    df = pd.concat(dfs, ignore_index=True)
    
    # Calculate Mean Reward per Condition per Algo
    summary = df.groupby(["condition", "algo"])["reward"].mean().reset_index()
    
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Bar Chart: Reward by Condition and Algo
    sns.barplot(data=df, x="condition", y="reward", hue="algo", errorbar='sd')
    
    plt.title("Robustness Evaluation: Reward under Stress Conditions")
    plt.ylabel("Average Reward")
    plt.xlabel("Condition")
    plt.xticks(rotation=15)
    plt.tight_layout()
    
    plt.savefig("results/robustness_chart.png")
    print("Saved results/robustness_chart.png")

if __name__ == "__main__":
    main()
