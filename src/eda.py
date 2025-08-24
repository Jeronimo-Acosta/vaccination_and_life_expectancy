def run_eda() :
    """
    Calculates various statistical parameters for the five datasets, grouped by country and later by 
    year as well. Uses the country average to impute missing values where appropriate. Creates companion
    datasets with annual averages to later perform inferential statistical analysis: correlation 
    matrix, linear regressions, and hypothesis tests.
    """    
   

    import matplotlib.pyplot as plt
    import numpy as np
    import os
    import pandas as pd
    import seaborn as sns
    import statsmodels.api as sm
    from scipy import stats
    from src.etl import run_etl


    # RELATIVE BASE PATH FROM THE CURRENT FILE (SRC/EDA.PY) TO DATA/PROCESSED AND DATA/FIGURES

    BASE_DIR = os.path.dirname(os.path.dirname(__file__))
    PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed")
    FIGURES_PATH = os.path.join(BASE_DIR, "data", "figures")
    

    # LOAD DATA ALREADY PROCESSED BY ETL

    datasets = run_etl()    


    # FOR EACH DATASET, CALCULATE STATISTICS GROUPED BY COUNTRY

    all_stats_list = []

    for dataset_name, dataset in datasets.items():
        values_col = [col for col in dataset.columns if col not in ['Entity', 'Year']]
        values_col_grouped = dataset.groupby('Entity')

        for col in values_col:
            df_stats = pd.DataFrame({
                f"{col}_mean": values_col_grouped[col].mean(),
                f"{col}_median": values_col_grouped[col].median(),
                f"{col}_mode": values_col_grouped[col].agg(lambda x: x.mode().iloc[0] if not x.mode().empty else None),
                f"{col}_std": values_col_grouped[col].std(),
                f"{col}_var": values_col_grouped[col].var(),
                f"{col}_q25": values_col_grouped[col].quantile(0.25),
                f"{col}_q50": values_col_grouped[col].quantile(0.50),
                f"{col}_q75": values_col_grouped[col].quantile(0.75),
                f"{col}_min": values_col_grouped[col].min(),
                f"{col}_max": values_col_grouped[col].max(),
                f"{col}_range": values_col_grouped[col].max() - values_col_grouped[col].min()
            })        
            all_stats_list.append(df_stats)        
    
    child_mortality_stats = pd.DataFrame(all_stats_list[0])
    gdp_stats = pd.DataFrame(all_stats_list[1])
    life_expectancy_stats = pd.DataFrame(all_stats_list[2])
    literacy_stats = pd.DataFrame(all_stats_list[3])
    vaccination_coverage_stats = pd.DataFrame(all_stats_list[4])

    stats_map = {
        "child_mortality": child_mortality_stats,
        "gdp": gdp_stats,
        "life_expectancy": life_expectancy_stats,
        "literacy": literacy_stats,
        "vaccination_coverage": vaccination_coverage_stats
    }


    # MISSING VALUE IMPUTATION. FOR EACH DATASET, MISSING VALUES ARE IMPUTED USING THE CORRESPONDING COUNTRY'S AVERAGE BECAUSE THE MISSING DATA IS RANDOMLY DISTRIBUTED

    for dataset_name, dataset in datasets.items():
        value_col = [col for col in dataset.columns if col not in ['Entity', 'Year']][0]
        dataset[value_col] = dataset.apply(
            lambda row: stats_map[dataset_name].loc[row['Entity'], f"{value_col}_mean"] 
                        if pd.isnull(row[value_col]) 
                        else row[value_col],
            axis=1
        )

        
    # NEW AUTOMATED EXPLORATORY ANALYSIS FOR ALL DATASETS FOR VERIFICATION

    for dataset_name, dataset in datasets.items():
        print(f"\n{'='*80}") # Separator.
        print(f"EXPLORATORY ANALYSIS FOR: {dataset_name.upper()}")
        print(f"{'='*80}\n") # Separator.           
        print(dataset.head(100))        
        print(dataset.info())        

        for column in dataset.columns:
            print(f"\nColumn: {column}")
            print(dataset[column].unique())
            print("Number of nulls:", dataset[column].isnull().sum())            
            print("-" * 80) # Separator.         
   

    # FOR EACH DATASET, CALCULATE MEAN GROUPED BY YEAR

    annual_means_list = []

    for dataset_name, dataset in datasets.items():
        values_col = [col for col in dataset.columns if col not in ['Entity', 'Year']]
        values_col_grouped = dataset.groupby('Year')
        
        for col in values_col:
            df_means = pd.DataFrame({
                f"{col}_mean": values_col_grouped[col].mean()            
            })        
            annual_means_list.append(df_means)

    child_mortality_annual_means = pd.DataFrame(annual_means_list[0])
    gdp_annual_means = pd.DataFrame(annual_means_list[1])
    life_expectancy_annual_means = pd.DataFrame(annual_means_list[2])
    literacy_annual_means = pd.DataFrame(annual_means_list[3])
    vaccination_coverage_annual_means = pd.DataFrame(annual_means_list[4])  


    # CORRELATION MATRIX

    # List of annual DataFrames (convert "Year" to column and rename)
    df_list = [
        child_mortality_annual_means.reset_index().rename(
            columns={child_mortality_annual_means.columns[0]: 'Child mortality'}),
        gdp_annual_means.reset_index().rename(
            columns={gdp_annual_means.columns[0]: 'GDP'}),
        life_expectancy_annual_means.reset_index().rename(
            columns={life_expectancy_annual_means.columns[0]: 'Life expectancy'}),
        literacy_annual_means.reset_index().rename(
            columns={literacy_annual_means.columns[0]: 'Literacy'}),
        vaccination_coverage_annual_means.reset_index().rename(
            columns={vaccination_coverage_annual_means.columns[0]: 'Vaccination coverage'})
    ]

    # Filter to keep only 1980 - 2019
    annual_data = df_list[0][(df_list[0]['Year'] >= 1980) & (df_list[0]['Year'] <= 2019)]

    for df in df_list[1:]:
        df_filtered = df[(df['Year'] >= 1980) & (df['Year'] <= 2019)]
        annual_data = pd.merge(annual_data, df_filtered, on = 'Year', how = 'inner')

    corr_matrix = annual_data.drop(columns=['Year']).corr()

    # Heatmap
    plt.figure(figsize = (10, 8))
    sns.heatmap(corr_matrix, annot = True, cmap = 'coolwarm', center = 0, fmt = ".2f")
    plt.title('Correlation Matrix (1980-2019)', pad = 20, fontsize = 14)
    plt.xticks(rotation = 45)
    plt.yticks(rotation = 0)
    plt.tight_layout()

    # Save correlation matrix
    plt.savefig(os.path.join(FIGURES_PATH, 'correlation_matrix.png'), dpi=300, bbox_inches='tight')
    #plt.show()


    # REGRESSION AND HYPOTHESIS TESTING

    def perform_regression_and_test(x_var, y_var, h0, h1):
        """
        Performs linear regressions between dataset variables and various hypothesis tests.
        The time interval is 1980 - 2019.
        """


        # LINEAR REGRESSION
        
        print("\n" + "="*80) # Separator
        print(f"LINEAR REGRESSION ({x_var} vs {y_var}) | 1980-2019")
        print(f"H0: {h0}")
        print(f"H1: {h1}")
        print("="*80) # Separator
        
        clean_data = annual_data[[x_var, y_var]].dropna()
        if len(clean_data) == 0:
            print("❌ No valid data available for regression.")
            return
        
        X = sm.add_constant(clean_data[x_var])
        y = clean_data[y_var]
        model = sm.OLS(y, X).fit()        
        print(model.summary())
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        sns.regplot(x = x_var, y = y_var, data = clean_data, ax = ax1, ci = 95)
        ax1.set_title(f'Regression: {x_var} vs {y_var}\nCoef: {model.params.iloc[1]:.4f} (p = {model.pvalues.iloc[1]:.4f})\n'f'R² = {model.rsquared:.3f}')
       
        residuals = model.resid
        sns.histplot(residuals, kde=True, ax=ax2)
        ax2.axvline(0, color = 'r', linestyle = '--')
        ax2.set_title('Residuals distribution')

        plt.savefig(os.path.join(FIGURES_PATH, f'{x_var.lower()}_vs_{y_var.lower()}_regression.png'),
                    dpi = 300, bbox_inches = 'tight')
        #plt.show()
        

        # HYPOTHESIS TESTING

        try:
            shapiro_test = stats.shapiro(residuals)
            print(f"\nResidual normality test (Shapiro-Wilk):")
            print(f"Statistic = {shapiro_test[0]:.4f}, p-value = {shapiro_test[1]:.4f}")           
            print("\nROBUSTNESS EVALUATION:")
            print("-" * 50) # Separator.

            if model.pvalues.iloc[1] < 0.05:
                print(f"✅ Significant effect of '{x_var}' on '{y_var}' (p={model.pvalues.iloc[1]:.4f})")
            else:
                print(f"⚠️ No significant effect (p={model.pvalues.iloc[1]:.4f})")
                
            if shapiro_test[1] > 0.05:
                print(f"✅ Normally distributed residuals (p={shapiro_test[1]:.4f})")
            else:
                print(f"⚠️ Non-normal residuals (p={shapiro_test[1]:.4f})")
                
            print(f"📊 Explained variance (R²): {model.rsquared:.3f}")
            
            ci = model.conf_int().iloc[1]

            if ci[0] * ci[1] > 0:
                print(f"✅ Confidence interval does NOT include 0: [{ci[0]:.4f}, {ci[1]:.4f}]")
            else:
                print(f"⚠️ Confidence interval includes 0: [{ci[0]:.4f}, {ci[1]:.4f}]")
                
        except Exception as e:
            print(f"\n❌ Error in diagnostic tests: {str(e)}")

        print("="*80 + "\n") # Separator.

    # HYPOTHESIS TESTING
    
    # Vaccination vs Life expectancy
    perform_regression_and_test(
        x_var = 'Vaccination coverage',
        y_var = 'Life expectancy',
        h0 = 'β = 0 (no effect)',
        h1 = 'β ≠ 0 (effect exists)'
    )

    # Vaccination vs Child mortality
    perform_regression_and_test(
        x_var = 'Vaccination coverage',
        y_var = 'Child mortality',
        h0 = 'β = 0 (no effect)',
        h1 = 'β ≠ 0 (effect exists)'
    )

    # Vaccination vs Literacy
    perform_regression_and_test(
        x_var = 'Literacy',
        y_var = 'Vaccination coverage',    
        h0 = 'β = 0 (no relationship)',
        h1 = 'β ≠ 0 (relationship exists)'
    )

    # Vaccination vs GDP
    perform_regression_and_test(    
        x_var = 'GDP',
        y_var = 'Vaccination coverage',
        h0 = 'β = 0 (no relationship)',
        h1 = 'β ≠ 0 (relationship exists)'
    )

    # Life expectancy vs Literacy
    perform_regression_and_test(
        x_var = 'Literacy',
        y_var = 'Life expectancy',    
        h0 = 'β = 0 (no relationship)',
        h1 = 'β ≠ 0 (relationship exists)'
    )


    # EXPORT OF ORIGINAL PROCESSED DATASETS AND MEANS DATASETS AS .CSV INTO DATA/PROCESSED

    for dataset_name, dataset in datasets.items():
        file_path = os.path.join(PROCESSED_DATA_PATH, f"{dataset_name}_processed.csv")
        dataset.to_csv(file_path, index = False) 

    child_mortality_annual_means.to_csv(os.path.join(PROCESSED_DATA_PATH, "child_mortality_annual_means.csv"), index = True)
    gdp_annual_means.to_csv(os.path.join(PROCESSED_DATA_PATH, "gdp_annual_means.csv"), index = True)
    life_expectancy_annual_means.to_csv(os.path.join(PROCESSED_DATA_PATH, "life_expectancy_annual_means.csv"), index = True)
    literacy_annual_means.to_csv(os.path.join(PROCESSED_DATA_PATH, "literacy_annual_means.csv"), index = True)
    vaccination_coverage_annual_means.to_csv(os.path.join(PROCESSED_DATA_PATH, "vaccination_coverage_annual_means.csv"), index = True)