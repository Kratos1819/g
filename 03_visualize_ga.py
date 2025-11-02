# pip install pandas seaborn matplotlib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Small helper that creates sample plots for a dataframe
def make_plots(df, numeric_col_x, numeric_col_y):
    # 1) Histogram
    plt.figure()
    sns.histplot(df[numeric_col_x].dropna(), kde=True)
    plt.title(f'Histogram of {numeric_col_x}')
    plt.savefig('histogram.png')
    plt.close()

    # 2) Scatter plot
    plt.figure()
    sns.scatterplot(x=df[numeric_col_x], y=df[numeric_col_y])
    plt.title(f'{numeric_col_x} vs {numeric_col_y}')
    plt.savefig('scatter.png')
    plt.close()

    # 3) Correlation heatmap
    plt.figure(figsize=(6, 5))
    corr = df.select_dtypes(include=['number']).corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Correlation heatmap')
    plt.savefig('heatmap.png')
    plt.close()

# Example usage:
df = sns.load_dataset('penguins').dropna()
make_plots(df, 'bill_length_mm', 'body_mass_g')
