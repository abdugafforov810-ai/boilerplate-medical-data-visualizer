import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


# 1. Import medical examination data
df = pd.read_csv('medical_examination.csv')


# 2. Create the overweight column using the dataset's BMI rule
df['overweight'] = (
    df['weight'] / (df['height'] / 100) ** 2 > 25
).astype(int)


# 3. Normalize cholesterol and glucose values
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)


# 4. Draw the categorical plot
def draw_cat_plot():

    # 5. Convert the selected columns into long format
    df_cat = pd.melt(
        df,
        id_vars=['cardio'],
        value_vars=[
            'cholesterol',
            'gluc',
            'smoke',
            'alco',
            'active',
            'overweight'
        ]
    )

    # 6. Group the data and calculate category counts
    df_cat = (
        df_cat.groupby(['cardio', 'variable', 'value'])
        .size()
        .reset_index(name='total')
    )

    # 7. Create the categorical bar plot
    cat_plot = sns.catplot(
        data=df_cat,
        x='variable',
        y='total',
        hue='value',
        col='cardio',
        kind='bar',
        order=[
            'active',
            'alco',
            'cholesterol',
            'gluc',
            'overweight',
            'smoke'
        ]
    )

    # 8. Get the matplotlib figure
    fig = cat_plot.figure

    # 9. Save and return the figure
    fig.savefig('catplot.png')
    return fig


# 10. Draw the correlation heat map
def draw_heat_map():

    # 11. Clean the medical examination data
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12. Calculate the correlation matrix
    corr = df_heat.corr()

    # 13. Generate a mask for the upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14. Create the matplotlib figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # 15. Draw the correlation heat map
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt='.1f',
        cmap='coolwarm',
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.5},
        xticklabels=True,
        yticklabels=True,
        ax=ax
    )

    fig.tight_layout()

    # 16. Save and return the figure
    fig.savefig('heatmap.png')
    return fig
