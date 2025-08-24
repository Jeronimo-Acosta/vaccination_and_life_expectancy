def run_etl():       
    """
    Loads the five datasets from data/raw. Performs a brief exploratory analysis. Removes data
    associated with locations that are not official countries and columns that are not of interest.
    Some columns are renamed. Returns the five cleaned datasets inside a dictionary of DataFrames.
    """


    import os
    import pandas as pd
    

    # RELATIVE BASE PATH FROM THE CURRENT FILE (SRC/ETL.PY) TO DATA/RAW

    BASE_DIR = os.path.dirname(os.path.dirname(__file__))
    RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw")


    # DATASETS LOADING

    child_mortality = pd.read_csv(os.path.join(RAW_DATA_PATH, "under_five_mortality_rate_raw.csv"))
    gdp = pd.read_csv(os.path.join(RAW_DATA_PATH, "gross_domestic_product_raw.csv"))
    life_expectancy = pd.read_csv(os.path.join(RAW_DATA_PATH, "life_expectancy_raw.csv"))
    literacy = pd.read_csv(os.path.join(RAW_DATA_PATH, "literacy_raw.csv"))
    vaccination_coverage = pd.read_csv(os.path.join(RAW_DATA_PATH, "global_vaccination_coverage_raw.csv"))
    datasets = {
        "child_mortality": child_mortality,
        "gdp": gdp,
        "life_expectancy": life_expectancy,
        "literacy": literacy,
        "vaccination_coverage": vaccination_coverage,        
    }


    # AUTOMATED EXPLORATORY ANALYSIS FOR ALL DATASETS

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
                            

    # REMOVAL OF LOCATIONS THAT ARE NOT OFFICIAL COUNTRIES AND "CODE" COLUMNS

    un_countries = [ #Official list of countries (source: United Nations).
    "Afghanistan", "Albania", "Algeria", "Andorra", "Angola", "Antigua and Barbuda",
    "Argentina", "Armenia", "Australia", "Austria", "Azerbaijan", "Bahamas",
    "Bahrain", "Bangladesh", "Barbados", "Belarus", "Belgium", "Belize",
    "Benin", "Bhutan", "Bolivia", "Bosnia and Herzegovina", "Botswana", "Brazil",
    "Brunei", "Bulgaria", "Burkina Faso", "Burundi", "Cambodia", "Cameroon",
    "Canada", "Cape Verde", "Central African Republic", "Chad", "Chile", "China",
    "Colombia", "Comoros", "Democratic Republic of the Congo", "Republic of the Congo",
    "Costa Rica", "Croatia", "Cuba", "Cyprus", "Czech Republic", "Denmark", "Djibouti",
    "Dominica", "Dominican Republic", "Ecuador", "Egypt", "El Salvador",
    "Equatorial Guinea", "Eritrea", "Estonia", "Eswatini", "Ethiopia", "Fiji",
    "Finland", "France", "Gabon", "The Gambia", "Georgia", "Germany", "Ghana",
    "Greece", "Grenada", "Guatemala", "Guinea", "Guinea-Bissau", "Guyana", "Haiti",
    "Honduras", "Hungary", "Iceland", "India", "Indonesia", "Iran", "Iraq",
    "Ireland", "Israel", "Italy", "Ivory Coast", "Jamaica", "Japan", "Jordan",
    "Kazakhstan", "Kenya", "Kiribati", "Kuwait", "Kyrgyzstan", "Laos", "Latvia",
    "Lebanon", "Lesotho", "Liberia", "Libya", "Liechtenstein", "Lithuania",
    "Luxembourg", "Madagascar", "Malawi", "Malaysia", "Maldives", "Mali", "Malta",
    "Marshall Islands", "Mauritania", "Mauritius", "Mexico", "Micronesia",
    "Moldova", "Monaco", "Mongolia", "Montenegro", "Morocco", "Mozambique",
    "Myanmar", "Namibia", "Nauru", "Nepal", "Netherlands", "New Zealand", "Nicaragua",
    "Niger", "Nigeria", "North Korea", "North Macedonia", "Norway", "Oman",
    "Pakistan", "Palau", "Panama", "Papua New Guinea", "Paraguay", "Peru",
    "Philippines", "Poland", "Portugal", "Qatar", "Romania", "Russia", "Rwanda",
    "Saint Kitts and Nevis", "Saint Lucia", "Saint Vincent and the Grenadines",
    "Samoa", "San Marino", "Sao Tome and Principe", "Saudi Arabia", "Senegal",
    "Serbia", "Seychelles", "Sierra Leone", "Singapore", "Slovakia", "Slovenia",
    "Solomon Islands", "Somalia", "South Africa", "South Korea", "South Sudan",
    "Spain", "Sri Lanka", "Sudan", "Suriname", "Sweden", "Switzerland", "Syria",
    "Tajikistan", "Tanzania", "Thailand", "Timor-Leste", "Togo", "Tonga",
    "Trinidad and Tobago", "Tunisia", "Turkey", "Turkmenistan", "Tuvalu", "Uganda",
    "Ukraine", "United Arab Emirates", "United Kingdom", "United States", "Uruguay",
    "Uzbekistan", "Vanuatu", "Venezuela", "Vietnam", "Yemen", "Zambia", "Zimbabwe"
    ]

    for dataset_name, data in datasets.items():
        datasets[dataset_name] = data[data['Entity'].isin(un_countries)].copy()
        datasets[dataset_name].drop(columns=['Code'], inplace=True)


    # IN VACCINATION_COVERAGE, ONLY THE DTP3 VACCINE COLUMN WILL BE STUDIED, WHICH IS RENAMED 

    datasets["vaccination_coverage"] = datasets["vaccination_coverage"][
        [
            "Entity",
            "Year",            
            "Share of one-year-olds who have received three doses of combined diphtheria, tetanus toxoid and pertussis-containing vaccine (DTP3)"
        ]
    ]
    datasets["vaccination_coverage"] = datasets["vaccination_coverage"].rename(
        columns={
            "Share of one-year-olds who have received three doses of combined diphtheria, tetanus toxoid and pertussis-containing vaccine (DTP3)": "DTP3 coverage among one-year-olds"
        }
    )


    # COLUMN IN LIFE_EXPECTANCY IS RENAMED

    datasets["life_expectancy"] = datasets["life_expectancy"].rename(
        columns={
            "Period life expectancy at birth - Sex: total - Age: 0": "Life expectancy at birth"
        }
    )
    
    return datasets